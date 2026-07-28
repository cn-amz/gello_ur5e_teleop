"""Offline contracts for checkerboard intrinsic calibration and pose recovery."""

import inspect
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calibration.common import CalibrationSessionWriter, object_points
from calibration.solve_calibration import (
    estimate_board_poses,
    fit_intrinsics,
    load_completed_session,
)
import calibration.solve_calibration as solve_calibration


def raises_value_error(action, message):
    """Assert that malformed input is rejected with a useful error."""
    try:
        action()
    except ValueError as exc:
        assert message in str(exc), str(exc)
        return
    raise AssertionError("expected ValueError")


def synthetic_checkerboard_samples(camera_matrix, distortion, *, image_size, count):
    """Create exact checkerboard projections from varied, front-facing board poses."""
    samples = []
    for index in range(count):
        rotation_vector = np.array([
            0.08 * ((index % 4) - 1.5),
            0.06 * (((index // 4) % 4) - 1.5),
            0.03 * ((index % 3) - 1),
        ])
        translation_vector = np.array([
            0.025 * ((index % 5) - 2),
            0.020 * (((index // 5) % 3) - 1),
            0.55 + 0.025 * (index % 4),
        ])
        corners, _ = cv2.projectPoints(
            object_points(), rotation_vector, translation_vector, camera_matrix, distortion
        )
        samples.append({
            "corners": corners.reshape(-1, 2).tolist(),
            "image_size": list(image_size),
            "expected_rvec": rotation_vector,
            "expected_tvec": translation_vector,
        })
    return samples


def completed_session(root, *, image_size=(640, 480)):
    """Create a disk-backed Task 1 session with one synthetically detected board."""
    writer = CalibrationSessionWriter.create(root, mode="eye-in-hand", camera="d435i")
    sample = synthetic_checkerboard_samples(
        np.array([[600.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]]),
        np.zeros(5),
        image_size=image_size,
        count=1,
    )[0]
    writer.write_sample(
        np.zeros((image_size[1], image_size[0], 3), np.uint8),
        {"q_rad": [0.0] * 6, "tcp_pose": [0.0] * 6, "corners": sample["corners"]},
    )
    return sample


def test_intrinsic_calibration_on_synthetic_projections():
    """A wrong calibration routine would not recover exact noise-free intrinsics."""
    camera_matrix = np.array([[600.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
    distortion = np.zeros(5)
    samples = synthetic_checkerboard_samples(camera_matrix, distortion, image_size=(640, 480), count=16)

    fitted_matrix, fitted_distortion, rms, errors = fit_intrinsics(samples)

    assert rms < 1e-4
    assert np.max(np.abs(fitted_matrix - camera_matrix)) < 1e-2
    assert fitted_distortion.shape == (5,)
    assert len(errors) == 16
    assert max(errors) < 1e-4


def test_load_completed_session_reads_task_one_layout():
    """A loader that ignores finalized records would pass incomplete acquisitions onward."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        expected = completed_session(root)

        manifest, samples = load_completed_session(root)

        assert manifest["sample_count"] == 1
        assert len(samples) == 1
        assert samples[0]["image"] == "images/000000.png"
        assert np.allclose(samples[0]["corners"], expected["corners"])


def test_load_completed_session_rejects_incomplete_or_invalid_sessions():
    """Invalid stored sessions must fail before they reach OpenCV calibration."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        raises_value_error(lambda: load_completed_session(root), "completion JSON")

        completed_session(root)
        (root / "samples/000000.json").unlink()
        raises_value_error(lambda: load_completed_session(root), "completion JSON")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        completed_session(root)
        (root / "images/000000.png").unlink()
        raises_value_error(lambda: load_completed_session(root), "image")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        completed_session(root)
        sample_path = root / "samples/000000.json"
        sample = json.loads(sample_path.read_text(encoding="utf-8"))
        sample["image"] = "/tmp/outside-session.png"
        sample_path.write_text(json.dumps(sample), encoding="utf-8")
        raises_value_error(lambda: load_completed_session(root), "relative path")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        completed_session(root)
        sample_path = root / "samples/000000.json"
        sample = json.loads(sample_path.read_text(encoding="utf-8"))
        sample["image"] = "../outside-session.png"
        sample_path.write_text(json.dumps(sample), encoding="utf-8")
        raises_value_error(lambda: load_completed_session(root), "relative path")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        completed_session(root)
        manifest_path = root / "session.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["checkerboard_inner_corners"] = [11, 9]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        raises_value_error(lambda: load_completed_session(root), "checkerboard")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        writer = CalibrationSessionWriter.create(root, mode="eye-in-hand", camera="d435i")
        assert writer is not None
        raises_value_error(lambda: load_completed_session(root), "empty")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        completed_session(root)
        cv2.imwrite(str(root / "images/000000.png"), np.zeros((479, 640, 3), np.uint8))
        raises_value_error(lambda: load_completed_session(root), "image dimensions")


def test_board_pose_estimation_recovers_camera_from_board_transform():
    """Swapping pose direction or skipping solvePnP would break the recovered transform."""
    camera_matrix = np.array([[600.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
    samples = synthetic_checkerboard_samples(camera_matrix, np.zeros(5), image_size=(640, 480), count=2)

    poses = estimate_board_poses(samples, camera_matrix, np.zeros(5))

    assert len(poses) == 2
    for pose, sample in zip(poses, samples):
        expected_rotation, _ = cv2.Rodrigues(sample["expected_rvec"])
        assert pose.shape == (4, 4)
        assert np.allclose(pose[:3, :3], expected_rotation, atol=1e-6)
        assert np.allclose(pose[:3, 3], sample["expected_tvec"], atol=1e-6)
        assert np.array_equal(pose[3], [0.0, 0.0, 0.0, 1.0])


def test_solver_stays_offline_and_rejects_mixed_dimensions():
    """Networked capture and mixed image sizes are invalid in this offline solver."""
    assert "rtde" not in inspect.getsource(solve_calibration).lower()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        completed_session(root)
        manifest_path = root / "session.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["image_size"] = [320, 240]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        raises_value_error(lambda: load_completed_session(root), "image dimensions")


def main():
    test_intrinsic_calibration_on_synthetic_projections()
    test_load_completed_session_reads_task_one_layout()
    test_load_completed_session_rejects_incomplete_or_invalid_sessions()
    test_board_pose_estimation_recovers_camera_from_board_transform()
    test_solver_stays_offline_and_rejects_mixed_dimensions()
    print("PASS offline checkerboard calibration contracts")


if __name__ == "__main__":
    main()
