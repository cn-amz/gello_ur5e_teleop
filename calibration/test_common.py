"""No-hardware contracts for calibration geometry and session persistence."""

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calibration.common import (
    CHECKERBOARD_INNER_CORNERS,
    SQUARE_LENGTH_M,
    CalibrationSessionWriter,
    average_transforms,
    diversity_report,
    invert_transform,
    object_points,
    rotation_span_deg,
    rtde_pose_to_transform,
    transform_distance,
    validate_mode_camera,
)


def raises_value_error(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_geometry_and_mode_contracts():
    """Changing the checkerboard geometry or accepting a wrong camera is a bug."""
    assert CHECKERBOARD_INNER_CORNERS == (12, 9)
    assert SQUARE_LENGTH_M == 0.010
    points = object_points()
    assert points.shape == (108, 3)
    assert points.dtype == np.float32
    assert points[0].tolist() == [0.0, 0.0, 0.0]
    assert np.allclose(points[-1], [0.11, 0.08, 0.0])
    assert validate_mode_camera("eye-in-hand", "d435i") is None
    assert validate_mode_camera("eye-to-hand", "external") is None
    raises_value_error(lambda: validate_mode_camera("eye-in-hand", "external"))
    raises_value_error(lambda: validate_mode_camera("unknown", "d435i"))


def test_transform_contracts():
    """A bad pose conversion or inverse would corrupt every solved extrinsic."""
    transform = rtde_pose_to_transform([1, 2, 3, 0, 0, 0])
    assert np.array_equal(transform[:3, 3], [1.0, 2.0, 3.0])
    assert np.array_equal(transform @ invert_transform(transform), np.eye(4))

    quarter_turn = rtde_pose_to_transform([0, 0, 0, 0, 0, np.pi / 2])
    translation, degrees = transform_distance(np.eye(4), quarter_turn)
    assert translation == 0.0
    assert abs(degrees - 90.0) < 1e-10
    assert abs(rotation_span_deg([np.eye(4), quarter_turn]) - 90.0) < 1e-10
    assert diversity_report([np.eye(4), quarter_turn]) == {
        "translation_span_m": 0.0,
        "rotation_span_deg": 90.0,
    }

    averaged = average_transforms([np.eye(4), quarter_turn])
    _, average_degrees = transform_distance(np.eye(4), averaged)
    assert abs(average_degrees - 45.0) < 1e-10

    raises_value_error(lambda: invert_transform(np.eye(3)))
    raises_value_error(lambda: transform_distance(np.eye(4), np.eye(3)))
    raises_value_error(lambda: rotation_span_deg([np.eye(3)]))


def test_writer_publishes_completed_image_and_sample():
    """A published sample must have a finalized image and complete schema."""
    with tempfile.TemporaryDirectory() as temporary_directory:
        root = Path(temporary_directory) / "session"
        writer = CalibrationSessionWriter.create(root, mode="eye-in-hand", camera="d435i")
        payload = {
            "q_rad": [0.0] * 6,
            "tcp_pose": [0.0] * 6,
            "host_timestamp_ns": 123,
            "corners": [[float(i), 1.0] for i in range(108)],
        }
        writer.write_sample(np.zeros((12, 12, 3), np.uint8), payload)

        image_path = root / "images/000000.png"
        sample_path = root / "samples/000000.json"
        assert image_path.exists()
        saved = json.loads(sample_path.read_text(encoding="utf-8"))
        assert saved["q_rad"] == [0.0] * 6
        assert saved["tcp_pose"] == [0.0] * 6
        assert saved["image"] == "images/000000.png"
        assert saved["image_size"] == [12, 12]
        manifest = json.loads((root / "session.json").read_text(encoding="utf-8"))
        assert manifest["mode"] == "eye-in-hand"
        assert manifest["camera"] == "d435i"
        assert manifest["sample_count"] == 1
        assert manifest["image_size"] == [12, 12]


def test_writer_rejects_malformed_samples_before_publishing():
    """Malformed robot data or images must not become completed samples."""
    with tempfile.TemporaryDirectory() as temporary_directory:
        root = Path(temporary_directory) / "session"
        writer = CalibrationSessionWriter.create(root, mode="eye-in-hand", camera="d435i")
        valid = {"q_rad": [0.0] * 6, "tcp_pose": [0.0] * 6}
        raises_value_error(lambda: writer.write_sample(None, valid))
        raises_value_error(lambda: writer.write_sample(np.zeros((4, 4, 3), np.uint8),
                                                        {"q_rad": [0.0] * 5, "tcp_pose": [0.0] * 6}))
        raises_value_error(lambda: writer.write_sample(np.zeros((4, 4, 3), np.uint8),
                                                        {"q_rad": [0.0] * 6, "tcp_pose": [0.0] * 5}))
        writer.write_sample(np.zeros((4, 4, 3), np.uint8), valid)
        raises_value_error(lambda: writer.write_sample(np.zeros((5, 4, 3), np.uint8), valid))
        assert not (root / "samples/000001.json").exists()


def main():
    test_geometry_and_mode_contracts()
    test_transform_contracts()
    test_writer_publishes_completed_image_and_sample()
    test_writer_rejects_malformed_samples_before_publishing()
    print("PASS calibration common contracts")


if __name__ == "__main__":
    main()
