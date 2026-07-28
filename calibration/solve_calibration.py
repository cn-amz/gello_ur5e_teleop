"""Offline checkerboard calibration from finalized session files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image

from calibration.common import object_points, validate_checkerboard_metadata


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
    validate_checkerboard_metadata(manifest)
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
        _corners(sample)
        samples.append(sample)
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
