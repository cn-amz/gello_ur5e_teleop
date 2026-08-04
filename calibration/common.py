"""Shared geometry and durable session storage for checkerboard calibration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image


# Physical board has 12×9 squares, therefore OpenCV sees 11×8 inner corners.
CHECKERBOARD_INNER_CORNERS = (11, 8)
SQUARE_LENGTH_M = 0.010
_MODE_CAMERAS = {"eye-in-hand": "d435i", "eye-to-hand": "external"}


def validate_mode_camera(mode: str, camera: str) -> None:
    """Ensure a calibration mode is used with its one compatible camera."""
    if _MODE_CAMERAS.get(mode) != camera:
        raise ValueError(f"{mode} requires its compatible camera")


def validate_checkerboard_metadata(metadata: Mapping[str, Any]) -> None:
    """Ensure persisted sessions use this calibration board's fixed geometry."""
    try:
        corners = tuple(metadata["checkerboard_inner_corners"])
        square_length = float(metadata["square_length_m"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("checkerboard metadata is missing or invalid") from exc
    if corners != CHECKERBOARD_INNER_CORNERS or square_length != SQUARE_LENGTH_M:
        raise ValueError("checkerboard metadata does not match the required board")


def object_points() -> np.ndarray:
    """Return checkerboard corner coordinates in board metres."""
    columns, rows = CHECKERBOARD_INNER_CORNERS
    grid = np.zeros((columns * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)
    grid[:, :2] *= SQUARE_LENGTH_M
    return grid


def _as_vector(values: Any, *, name: str, length: int) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (length,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite {length}D vector")
    return vector


def _as_transform(transform: Any, *, name: str = "transform") -> np.ndarray:
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite (4, 4) matrix")
    return matrix


def rtde_pose_to_transform(pose: Sequence[float]) -> np.ndarray:
    """Convert RTDE ``[x, y, z, rx, ry, rz]`` Rodrigues pose to ``base_T_tcp``."""
    values = _as_vector(pose, name="pose", length=6)
    rotation_vector = values[3:]
    angle = float(np.linalg.norm(rotation_vector))
    rotation = np.eye(3)
    if angle:
        axis = rotation_vector / angle
        cross = np.array(
            [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
        )
        rotation = np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * (cross @ cross)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = values[:3]
    return transform


def ur5e_flange_from_joint_angles(q_rad: Sequence[float]) -> np.ndarray:
    """Return ``base_link_T_flange`` from the six measured UR5e joint angles.

    This is the standard UR5e DH chain through the physical flange.  It is
    intentionally independent of the pendant TCP: ``getActualTCPPose()``
    includes the active tool offset and is therefore unsuitable as the moving
    robot pose in a flange hand-eye calibration.
    """
    joints = _as_vector(q_rad, name="q_rad", length=6)
    a = (0.0, -0.425, -0.3922, 0.0, 0.0, 0.0)
    d = (0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996)
    alpha = (np.pi / 2.0, 0.0, 0.0, np.pi / 2.0, -np.pi / 2.0, 0.0)
    transform = np.eye(4)
    for theta, link_a, link_d, twist in zip(joints, a, d, alpha):
        cosine, sine = np.cos(theta), np.sin(theta)
        twist_cosine, twist_sine = np.cos(twist), np.sin(twist)
        transform = transform @ np.array([
            [cosine, -sine * twist_cosine, sine * twist_sine, link_a * cosine],
            [sine, cosine * twist_cosine, -cosine * twist_sine, link_a * sine],
            [0.0, twist_sine, twist_cosine, link_d],
            [0.0, 0.0, 0.0, 1.0],
        ])
    return transform


def invert_transform(transform: Any) -> np.ndarray:
    """Return the rigid inverse of a homogeneous transform."""
    matrix = _as_transform(transform)
    inverse = np.eye(4)
    inverse[:3, :3] = matrix[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ matrix[:3, 3]
    return inverse


def _rotation_angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
    cosine = (np.trace(first.T @ second) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def transform_distance(first: Any, second: Any) -> tuple[float, float]:
    """Return translation distance in metres and relative rotation in degrees."""
    first_matrix = _as_transform(first, name="T_a")
    second_matrix = _as_transform(second, name="T_b")
    translation = float(np.linalg.norm(first_matrix[:3, 3] - second_matrix[:3, 3]))
    degrees = _rotation_angle_degrees(first_matrix[:3, :3], second_matrix[:3, :3])
    return translation, degrees


def rotation_span_deg(transforms: Sequence[Any]) -> float:
    """Return the largest pairwise orientation separation in degrees."""
    matrices = [_as_transform(transform) for transform in transforms]
    return max(
        (_rotation_angle_degrees(first[:3, :3], second[:3, :3])
         for first in matrices for second in matrices),
        default=0.0,
    )


def diversity_report(transforms: Sequence[Any]) -> dict[str, float]:
    """Summarise the maximum pairwise translation and rotation spread."""
    matrices = [_as_transform(transform) for transform in transforms]
    translation_span = max(
        (float(np.linalg.norm(first[:3, 3] - second[:3, 3]))
         for first in matrices for second in matrices),
        default=0.0,
    )
    return {
        "translation_span_m": translation_span,
        "rotation_span_deg": rotation_span_deg(matrices),
    }


def _rotation_matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        return np.array([0.25 * scale, (rotation[2, 1] - rotation[1, 2]) / scale,
                         (rotation[0, 2] - rotation[2, 0]) / scale,
                         (rotation[1, 0] - rotation[0, 1]) / scale])
    index = int(np.argmax(np.diag(rotation)))
    if index == 0:
        scale = 2.0 * np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])
        return np.array([(rotation[2, 1] - rotation[1, 2]) / scale, 0.25 * scale,
                         (rotation[0, 1] + rotation[1, 0]) / scale,
                         (rotation[0, 2] + rotation[2, 0]) / scale])
    if index == 1:
        scale = 2.0 * np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2])
        return np.array([(rotation[0, 2] - rotation[2, 0]) / scale,
                         (rotation[0, 1] + rotation[1, 0]) / scale, 0.25 * scale,
                         (rotation[1, 2] + rotation[2, 1]) / scale])
    scale = 2.0 * np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1])
    return np.array([(rotation[1, 0] - rotation[0, 1]) / scale,
                     (rotation[0, 2] + rotation[2, 0]) / scale,
                     (rotation[1, 2] + rotation[2, 1]) / scale, 0.25 * scale])


def _quaternion_to_rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ])


def average_rotation_matrices(rotations: Sequence[Any]) -> np.ndarray:
    """Average rotations using the Markley quaternion mean."""
    quaternions = []
    for rotation in rotations:
        matrix = np.asarray(rotation, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("rotation must be a finite (3, 3) matrix")
        quaternions.append(_rotation_matrix_to_quaternion(matrix))
    if not quaternions:
        raise ValueError("at least one rotation is required")
    accumulator = sum(np.outer(quaternion, quaternion) for quaternion in quaternions)
    _, vectors = np.linalg.eigh(accumulator)
    return _quaternion_to_rotation_matrix(vectors[:, -1])


def average_transforms(transforms: Sequence[Any]) -> np.ndarray:
    """Average SE(3) samples with a quaternion rotation mean and mean translation."""
    matrices = [_as_transform(transform) for transform in transforms]
    if not matrices:
        raise ValueError("at least one transform is required")
    average = np.eye(4)
    average[:3, :3] = average_rotation_matrices([matrix[:3, :3] for matrix in matrices])
    average[:3, 3] = np.mean([matrix[:3, 3] for matrix in matrices], axis=0)
    return average


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


class CalibrationSessionWriter:
    """Publish completed image/sample pairs in a calibration session directory."""

    def __init__(self, root: Path, manifest: dict[str, Any]):
        self.root = root
        self._manifest = manifest
        self._next_index = int(manifest["sample_count"])

    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        mode: str,
        camera: str,
        camera_metadata: Mapping[str, Any] | None = None,
    ) -> "CalibrationSessionWriter":
        """Create a new session manifest and its empty image/sample directories."""
        validate_mode_camera(mode, camera)
        root_path = Path(root)
        root_path.mkdir(parents=True, exist_ok=True)
        if (root_path / "session.json").exists():
            raise ValueError(f"session already exists: {root_path}")
        (root_path / "images").mkdir()
        (root_path / "samples").mkdir()
        metadata = {} if camera_metadata is None else _json_value(dict(camera_metadata))
        try:
            json.dumps(metadata, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("camera_metadata must be JSON-compatible") from exc
        manifest = {
            "format_version": 1,
            "started_at_ns": time.time_ns(),
            "ended_at_ns": None,
            "mode": mode,
            "camera": camera,
            "camera_metadata": metadata,
            "checkerboard_inner_corners": list(CHECKERBOARD_INNER_CORNERS),
            "square_length_m": SQUARE_LENGTH_M,
            "image_size": None,
            "sample_count": 0,
        }
        _write_json_atomic(root_path / "session.json", manifest)
        return cls(root_path, manifest)

    @classmethod
    def open_existing(cls, root: str | Path, *, mode: str, camera: str) -> "CalibrationSessionWriter":
        root_path = Path(root)
        manifest = json.loads((root_path / "session.json").read_text(encoding="utf-8"))
        if manifest.get("mode") != mode or manifest.get("camera") != camera:
            raise ValueError("existing session mode/camera does not match this capture")
        if not (root_path / "images").is_dir() or not (root_path / "samples").is_dir():
            raise ValueError("existing session directories are incomplete")
        return cls(root_path, manifest)

    def write_sample(self, image: Any, sample_payload: Mapping[str, Any]) -> Path:
        """Finalize a PNG, then atomically publish its matching JSON completion record."""
        array = _validate_image(image)
        payload = _validate_sample_payload(sample_payload)
        height, width = array.shape[:2]
        image_size = [int(width), int(height)]
        if self._manifest["image_size"] is None:
            self._manifest["image_size"] = image_size
        elif self._manifest["image_size"] != image_size:
            raise ValueError("image dimensions must match the session image_size")
        if "image_size" in payload and payload["image_size"] != image_size:
            raise ValueError("sample image_size must match the image dimensions")

        index = self._next_index
        name = f"{index:06d}"
        image_path = self.root / "images" / f"{name}.png"
        sample_path = self.root / "samples" / f"{name}.json"
        temporary_image = image_path.with_name(f".{name}.{uuid4().hex}.png.tmp")
        Image.fromarray(array).save(temporary_image, format="PNG")
        temporary_image.replace(image_path)

        record = dict(payload)
        record["image"] = image_path.relative_to(self.root).as_posix()
        record["image_size"] = image_size
        temporary_sample = sample_path.with_name(f".{name}.{uuid4().hex}.json.tmp")
        _write_json(temporary_sample, record)
        temporary_sample.replace(sample_path)

        self._next_index += 1
        self._manifest["sample_count"] = self._next_index
        _write_json_atomic(self.root / "session.json", self._manifest)
        return sample_path


def _validate_image(image: Any) -> np.ndarray:
    if image is None:
        raise ValueError("image is required")
    array = np.asarray(image)
    if array.ndim not in (2, 3) or array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError("image must have non-empty height and width")
    if array.ndim == 3 and array.shape[2] not in (1, 3, 4):
        raise ValueError("image must have 1, 3, or 4 channels")
    if array.dtype != np.uint8:
        raise ValueError("image must use uint8 pixels")
    return array


def _validate_sample_payload(sample_payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(sample_payload, Mapping):
        raise ValueError("sample_payload must be a mapping")
    payload = _json_value(dict(sample_payload))
    if "q_rad" not in payload:
        raise ValueError("sample_payload requires q_rad")
    payload["q_rad"] = _as_vector(payload["q_rad"], name="q_rad", length=6).tolist()
    # Old sessions may still carry the pendant TCP pose.  Preserve it for
    # backwards-compatible reading, but never require or consume it in the
    # flange-calibration path.
    if "tcp_pose" in payload:
        payload["tcp_pose"] = _as_vector(
            payload["tcp_pose"], name="tcp_pose", length=6
        ).tolist()
    if "qd_rad_s" in payload:
        payload["qd_rad_s"] = _as_vector(payload["qd_rad_s"], name="qd_rad_s", length=6).tolist()
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("sample_payload must be JSON-compatible") from exc
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    _write_json(temporary, payload)
    temporary.replace(path)
