"""Offline checkerboard calibration from finalized session files."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image

from calibration.common import (
    CHECKERBOARD_INNER_CORNERS,
    diversity_report,
    invert_transform,
    object_points,
    rotation_span_deg,
    transform_distance,
    ur5e_flange_from_joint_angles,
    validate_mode_camera,
    validate_checkerboard_metadata,
)


METHODS = {
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
}


@dataclass(frozen=True)
class EyeToHandResult:
    """One fixed-camera solution and its per-sample consistency evidence."""

    base_T_camera: np.ndarray
    flange_T_board: np.ndarray
    residuals: list[dict[str, float]]


def _read_completion_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"completion JSON is missing or unreadable: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"completion JSON must be an object: {path}")
    return payload


def _image_size(value: Any, *, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} image dimensions must be [width, height]")
    width, height = value
    if (isinstance(width, bool) or isinstance(height, bool)
            or not isinstance(width, (int, np.integer))
            or not isinstance(height, (int, np.integer))
            or width <= 0 or height <= 0):
        raise ValueError(f"{name} image dimensions must be positive integers")
    return int(width), int(height)


def _corners(sample: Mapping[str, Any]) -> np.ndarray:
    try:
        corners = np.asarray(sample["corners"], dtype=np.float32).reshape(-1, 1, 2)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("sample corners must be numeric image points") from exc
    if corners.shape != (len(object_points()), 1, 2) or not np.isfinite(corners).all():
        raise ValueError("sample corners must contain every finite checkerboard corner")
    return corners


def _detect_corners_from_image(image_path: Path) -> np.ndarray:
    """Detect the real board offline; failed detections are discarded."""
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"sample image is missing or unreadable: {image_path}")
    found, corners = cv2.findChessboardCornersSB(image, CHECKERBOARD_INNER_CORNERS)
    if not found:
        raise ValueError("checkerboard not found")
    return corners.reshape(-1, 2).astype(float)


def _calibration_inputs(samples: Sequence[Mapping[str, Any]]) -> tuple[list[np.ndarray], list[np.ndarray], tuple[int, int]]:
    if not samples:
        raise ValueError("cannot calibrate an empty session")
    try:
        image_size = _image_size(samples[0]["image_size"], name="sample")
    except (KeyError, TypeError) as exc:
        raise ValueError("sample image dimensions are required") from exc
    image_points = []
    for sample in samples:
        try:
            sample_size = _image_size(sample["image_size"], name="sample")
        except (KeyError, TypeError) as exc:
            raise ValueError("sample image dimensions are required") from exc
        if sample_size != image_size:
            raise ValueError("image dimensions must match across samples")
        image_points.append(_corners(sample))
    return [object_points() for _ in samples], image_points, image_size


def load_completed_session(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load only complete samples whose image and board metadata are valid."""
    root = Path(path)
    manifest = _read_completion_json(root / "session.json")
    # Old captures may carry the superseded 12×9-inner-corner metadata.
    # Raw PNG is authoritative: detect the actual 11×8 inner corners below.
    try:
        sample_count = manifest["sample_count"]
    except KeyError as exc:
        raise ValueError("completion JSON is missing sample_count") from exc
    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise ValueError("completion JSON sample_count must be an integer")
    if sample_count <= 0:
        raise ValueError("cannot load an empty session")
    manifest_size = _image_size(manifest.get("image_size"), name="manifest")

    samples = []
    for index in range(sample_count):
        sample = _read_completion_json(root / "samples" / f"{index:06d}.json")
        try:
            relative_image = sample["image"]
        except KeyError as exc:
            raise ValueError("sample completion JSON is missing its image") from exc
        if not isinstance(relative_image, str) or not relative_image:
            raise ValueError("sample image path is invalid")
        relative_path = Path(relative_image)
        root_path = root.resolve()
        image_path = (root_path / relative_path).resolve()
        if relative_path.is_absolute() or not image_path.is_relative_to(root_path):
            raise ValueError("sample image path must be a relative path inside the session")
        try:
            with Image.open(image_path) as image:
                image.load()
                actual_size = image.size
        except (OSError, ValueError) as exc:
            raise ValueError(f"sample image is missing or unreadable: {image_path}") from exc
        sample_size = _image_size(sample.get("image_size"), name="sample")
        if actual_size != manifest_size or sample_size != manifest_size:
            raise ValueError("image dimensions must match the manifest")
        if "corners" not in sample:
            try:
                sample["corners"] = _detect_corners_from_image(image_path).tolist()
            except ValueError:
                continue
        _corners(sample)
        samples.append(sample)
    if not samples:
        raise ValueError("no saved image contains the required 11x8 inner-corner board")
    return manifest, samples


def reprojection_errors(
    object_point_sets: Sequence[np.ndarray],
    image_point_sets: Sequence[np.ndarray],
    rotation_vectors: Sequence[np.ndarray],
    translation_vectors: Sequence[np.ndarray],
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
) -> list[float]:
    """Return RMS pixel reprojection error for each fitted checkerboard image."""
    errors = []
    for obj, image, rotation, translation in zip(
        object_point_sets, image_point_sets, rotation_vectors, translation_vectors
    ):
        projected, _ = cv2.projectPoints(obj, rotation, translation, camera_matrix, distortion)
        errors.append(float(np.sqrt(np.mean(np.square(projected - image)))))
    return errors


def fit_intrinsics(samples: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray, float, list[float]]:
    """Fit a pinhole camera matrix and distortion coefficients from checkerboard corners."""
    object_point_sets, image_point_sets, image_size = _calibration_inputs(samples)
    rms, camera_matrix, distortion, rotations, translations = cv2.calibrateCamera(
        object_point_sets, image_point_sets, image_size, None, None
    )
    return (
        camera_matrix,
        distortion.reshape(-1),
        float(rms),
        reprojection_errors(
            object_point_sets, image_point_sets, rotations, translations, camera_matrix, distortion
        ),
    )


def estimate_board_poses(
    samples: Sequence[Mapping[str, Any]], camera_matrix: np.ndarray, distortion: np.ndarray
) -> list[np.ndarray]:
    """Estimate one homogeneous ``camera_T_board`` pose per checkerboard sample."""
    _, image_point_sets, _ = _calibration_inputs(samples)
    poses = []
    for image_points in image_point_sets:
        solved, rotation_vector, translation_vector = cv2.solvePnP(
            object_points(), image_points, camera_matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not solved:
            raise ValueError("could not estimate board pose")
        rotation, _ = cv2.Rodrigues(rotation_vector)
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = translation_vector.reshape(3)
        poses.append(pose)
    return poses


def _handeye(
    base_T_flange: Sequence[np.ndarray],
    camera_T_board: Sequence[np.ndarray],
    method: int,
) -> np.ndarray:
    if len(base_T_flange) != len(camera_T_board):
        raise ValueError("flange and board pose counts must match")
    if len(base_T_flange) < 15:
        raise ValueError("at least 15 samples are required")
    if rotation_span_deg(base_T_flange) < 20.0:
        raise ValueError("flange rotational span must be at least 20 degrees")
    rotation, translation = cv2.calibrateHandEye(
        [transform[:3, :3] for transform in base_T_flange],
        [transform[:3, 3] for transform in base_T_flange],
        [transform[:3, :3] for transform in camera_T_board],
        [transform[:3, 3] for transform in camera_T_board],
        method=method,
    )
    flange_T_camera = np.eye(4)
    flange_T_camera[:3, :3] = rotation
    flange_T_camera[:3, 3] = translation.reshape(3)
    if (
        not np.isfinite(flange_T_camera).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)
    ):
        raise ValueError("hand-eye solution is invalid; poses are underconstrained")
    return flange_T_camera


def solve_eye_in_hand(
    base_T_flange: Sequence[np.ndarray],
    camera_T_board: Sequence[np.ndarray],
) -> dict[str, np.ndarray]:
    """Recover ``flange_T_camera`` with both required hand-eye methods."""
    return {
        name: _handeye(base_T_flange, camera_T_board, method)
        for name, method in METHODS.items()
    }


def _average_fixed_camera_candidates(candidates: Sequence[np.ndarray]) -> np.ndarray:
    rotation_sum = sum(candidate[:3, :3] for candidate in candidates)
    left, _, right_transpose = np.linalg.svd(rotation_sum)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(left @ right_transpose)
    average = np.eye(4)
    average[:3, :3] = left @ correction @ right_transpose
    average[:3, 3] = np.mean(
        [candidate[:3, 3] for candidate in candidates], axis=0
    )
    return average


def solve_eye_to_hand(
    base_T_flange: Sequence[np.ndarray],
    external_T_board: Sequence[np.ndarray],
) -> dict[str, EyeToHandResult]:
    """Recover a fixed ``base_T_camera`` through the moving board transform."""
    # OpenCV forms the relative AX=XB pairs internally.  Supplying
    # board_T_external makes base_T_flange @ X @ board_T_external constant,
    # so the returned X is flange_T_board rather than a fictitious moving camera.
    board_T_external = [
        invert_transform(camera_T_board) for camera_T_board in external_T_board
    ]
    results = {}
    for name, method in METHODS.items():
        flange_T_board = _handeye(base_T_flange, board_T_external, method)
        candidates = [
            flange @ flange_T_board @ invert_transform(camera_T_board)
            for flange, camera_T_board in zip(base_T_flange, external_T_board)
        ]
        base_T_camera = _average_fixed_camera_candidates(candidates)
        residuals = []
        for candidate in candidates:
            translation, degrees = transform_distance(candidate, base_T_camera)
            residuals.append(
                {"translation_m": translation, "rotation_deg": degrees}
            )
        results[name] = EyeToHandResult(
            base_T_camera=base_T_camera,
            flange_T_board=flange_T_board,
            residuals=residuals,
        )
    return results


def _transform_name_inverse(name: str) -> str:
    try:
        parent, child = name.split("_T_", maxsplit=1)
    except ValueError as exc:
        raise ValueError("result transform must use parent_T_child notation") from exc
    if not parent or not child:
        raise ValueError("result transform must use parent_T_child notation")
    return f"{child}_T_{parent}"


def write_result(
    path: str | Path,
    *,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    image_size: Sequence[int],
    rms_reprojection_error: float,
    per_image_reprojection_errors: Sequence[float],
    extrinsics: Mapping[str, np.ndarray | EyeToHandResult],
    result_transform: str,
    base_T_flange: Sequence[np.ndarray],
    session_metadata: Mapping[str, Any],
) -> Path:
    """Write complete intrinsic, extrinsic, and quality evidence as JSON."""
    if set(extrinsics) != set(METHODS):
        raise ValueError("extrinsics must contain exactly park and horaud")
    sample_count = len(base_T_flange)
    if len(per_image_reprojection_errors) != sample_count:
        raise ValueError("per-image reprojection errors must match the sample count")
    inverse_transform = _transform_name_inverse(result_transform)
    method_payloads = {}
    forward_matrices = {}
    for name in METHODS:
        result = extrinsics[name]
        if isinstance(result, EyeToHandResult):
            forward = result.base_T_camera
            residuals = result.residuals
            if len(residuals) != sample_count:
                raise ValueError("fixed-camera residuals must match the sample count")
            flange_T_board = result.flange_T_board.tolist()
        else:
            forward = np.asarray(result, dtype=np.float64)
            residuals = []
            flange_T_board = None
        forward_matrices[name] = forward
        method_payload = {
            "transform": result_transform,
            "matrix": forward.tolist(),
            "inverse_transform": inverse_transform,
            "inverse_matrix": invert_transform(forward).tolist(),
            "residuals": residuals,
        }
        if flange_T_board is not None:
            method_payload["flange_T_board"] = flange_T_board
        method_payloads[name] = method_payload
    disagreement_translation, disagreement_degrees = transform_distance(
        forward_matrices["park"], forward_matrices["horaud"]
    )
    # Keep the values an operator normally consumes at the top of the JSON.
    output = {
        "summary": {
            "result_transform": result_transform,
            "recommended_method": "park",
            "sample_count": sample_count,
            "rms_reprojection_error_px": float(rms_reprojection_error),
            "park_horaud_disagreement": {
                "translation_mm": 1000.0 * disagreement_translation,
                "rotation_deg": disagreement_degrees,
            },
        },
        "intrinsics": {
            "camera_matrix": np.asarray(camera_matrix, dtype=np.float64).tolist(),
            "distortion_coefficients": np.asarray(distortion, dtype=np.float64).reshape(-1).tolist(),
            "image_size": [int(value) for value in image_size],
        },
        "recommended_extrinsics": {
            "method": "park",
            **method_payloads["park"],
        },
        "camera_matrix": np.asarray(camera_matrix, dtype=np.float64).tolist(),
        "distortion": np.asarray(distortion, dtype=np.float64).reshape(-1).tolist(),
        "image_size": [int(value) for value in image_size],
        "rms_reprojection_error": float(rms_reprojection_error),
        "per_image_reprojection_errors": [
            float(value) for value in per_image_reprojection_errors
        ],
        "sample_count": sample_count,
        "input_session": dict(session_metadata),
        "result_transform": result_transform,
        "methods": method_payloads,
        "method_disagreement": {
            "translation_m": disagreement_translation,
            "rotation_deg": disagreement_degrees,
        },
        "diversity": diversity_report(base_T_flange),
    }
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the one finalized session directory and optional result path."""
    parser = argparse.ArgumentParser(
        description="Solve an offline checkerboard camera-calibration session",
    )
    parser.add_argument("session", type=Path, help="completed calibration session directory")
    parser.add_argument(
        "--output",
        type=Path,
        help="result JSON path (defaults to SESSION/calibration_result.json)",
    )
    return parser.parse_args(argv)


def _solve_session(session: Path, output: Path) -> tuple[Path, dict[str, Any]]:
    """Fit one finalized session and write its complete result artifact."""
    manifest, samples = load_completed_session(session)
    try:
        mode = manifest["mode"]
        camera = manifest["camera"]
    except KeyError as exc:
        raise ValueError("completion JSON is missing mode or camera") from exc
    validate_mode_camera(mode, camera)
    base_T_flange = [
        ur5e_flange_from_joint_angles(sample["q_rad"]) for sample in samples
    ]
    camera_matrix, distortion, rms, per_image_errors = fit_intrinsics(samples)
    camera_T_board = estimate_board_poses(samples, camera_matrix, distortion)
    if mode == "eye-in-hand":
        extrinsics = solve_eye_in_hand(base_T_flange, camera_T_board)
        result_transform = "flange_T_d435i"
    else:
        extrinsics = solve_eye_to_hand(base_T_flange, camera_T_board)
        result_transform = "base_T_external_camera"
    written = write_result(
        output,
        camera_matrix=camera_matrix,
        distortion=distortion,
        image_size=manifest["image_size"],
        rms_reprojection_error=rms,
        per_image_reprojection_errors=per_image_errors,
        extrinsics=extrinsics,
        result_transform=result_transform,
        base_T_flange=base_T_flange,
        session_metadata=manifest,
    )
    return written, json.loads(written.read_text(encoding="utf-8"))


def _print_summary(result: Mapping[str, Any], output: Path) -> None:
    """Print the two named transforms and their physically meaningful difference."""
    print(f"[Calibration] Wrote {output}")
    for name in METHODS:
        method = result["methods"][name]
        print(f"[Calibration] {name} {method['transform']}:")
        print(np.array2string(np.asarray(method["matrix"]), precision=8))
    disagreement = result["method_disagreement"]
    print(
        "[Calibration] Park/Horaud disagreement: "
        f"{1000.0 * disagreement['translation_m']:.3f} mm, "
        f"{disagreement['rotation_deg']:.3f} deg"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the offline solver, returning nonzero when its quality gates reject data."""
    args = parse_args(argv)
    output = args.output if args.output is not None else args.session / "calibration_result.json"
    try:
        written, result = _solve_session(args.session, output)
    except (ValueError, OSError, json.JSONDecodeError, cv2.error) as exc:
        print(f"[Calibration] Solve failed: {exc}", file=sys.stderr)
        return 1
    _print_summary(result, written)
    return 0


if __name__ == "__main__":
    sys.exit(main())
