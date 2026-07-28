"""No-hardware behavior contracts for selected-camera calibration capture."""

import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calibration.capture_calibration import (
    CalibrationCapture,
    LatestFrameCache,
    blur_score,
    detect_checkerboard,
    start_selected_camera,
)
from calibration.common import CalibrationSessionWriter


def checkerboard_rgb(square_size=40):
    """Return a crisp 13-by-10 square board with 12-by-9 inner corners."""
    squares = np.full((10, 13), 255, dtype=np.uint8)
    squares[::2, ::2] = 0
    squares[1::2, 1::2] = 0
    board = np.kron(squares, np.ones((square_size, square_size), dtype=np.uint8))
    return np.repeat(board[:, :, None], 3, axis=2)


def stationary_state(timestamp=100):
    return {
        "q_rad": [0.0] * 6,
        "qd_rad_s": [0.0] * 6,
        "tcp_pose": [0.0] * 6,
        "host_timestamp_ns": timestamp,
    }


def sample_paths(root):
    return sorted((root / "samples").glob("*.json"))


def test_latest_cache_keeps_a_private_latest_rgb_frame():
    """Aliased RGB or stale auxiliary camera data must not leak into a save."""
    cache = LatestFrameCache()
    rgb = checkerboard_rgb()
    cache.update({"rgb": rgb, "host_timestamp_ns": 100, "depth": "ignored"})
    rgb[:, :, :] = 17

    cached = cache.latest()
    assert cached["host_timestamp_ns"] == 100
    assert np.any(cached["rgb"] != 17)
    assert set(cached) == {"rgb", "host_timestamp_ns"}


def test_capture_saves_sharp_stationary_checkerboard_once():
    """Removing a quality gate or writer call must prevent this completed sample."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        writer = CalibrationSessionWriter.create(root, mode="eye-in-hand", camera="d435i")
        capture = CalibrationCapture(writer, min_sharpness=20.0, max_joint_speed=0.02)

        capture.update_frame({"rgb": checkerboard_rgb(), "host_timestamp_ns": 100})
        assert capture.request_save() is None
        assert capture.consume_save_request(stationary_state()) == "saved"
        assert capture.consume_save_request(stationary_state()) == "no save requested"

        paths = sample_paths(root)
        assert len(paths) == 1
        saved = json.loads(paths[0].read_text(encoding="utf-8"))
        assert len(saved["corners"]) == 108
        assert saved["q_rad"] == [0.0] * 6
        assert saved["qd_rad_s"] == [0.0] * 6
        assert saved["tcp_pose"] == [0.0] * 6
        assert saved["host_timestamp_ns"] == 100


def test_capture_rejects_bad_quality_or_unsynchronised_inputs():
    """Each unsafe input must be rejected without a completion JSON."""
    blurred = cv2.GaussianBlur(checkerboard_rgb(), (31, 31), 0)
    assert blur_score(checkerboard_rgb()) > 20.0
    assert blur_score(blurred) < 20.0
    assert detect_checkerboard(checkerboard_rgb()).shape == (108, 2)

    cases = [
        (blurred, stationary_state(), "rejected: blurry"),
        (np.full_like(checkerboard_rgb(), 127), stationary_state(), "rejected: checkerboard not found"),
        (checkerboard_rgb(), {**stationary_state(), "qd_rad_s": [0.03] + [0.0] * 5}, "rejected: moving"),
        (checkerboard_rgb(), stationary_state(timestamp=99), "rejected: stale state"),
        (checkerboard_rgb(), stationary_state(timestamp=1_000_000_101), "rejected: stale frame"),
        (checkerboard_rgb(), {**stationary_state(), "tcp_pose": [float("nan")] * 6}, "rejected: invalid state"),
    ]
    for rgb, state, expected in cases:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "session"
            writer = CalibrationSessionWriter.create(root, mode="eye-in-hand", camera="d435i")
            capture = CalibrationCapture(writer, min_sharpness=20.0, max_joint_speed=0.02)
            capture.update_frame({"rgb": rgb, "host_timestamp_ns": 100})
            capture.request_save()
            assert capture.consume_save_request(state) == expected
            assert sample_paths(root) == []


def test_selected_camera_factory_constructs_only_the_requested_stream():
    """Selecting one camera must not touch the other hardware implementation."""
    cache = LatestFrameCache()
    constructed = []

    class D435iFake:
        def __init__(self, callback):
            constructed.append(("d435i", callback))

    class ExternalFake:
        def __init__(self, callback):
            constructed.append(("external", callback))

    stream = start_selected_camera(
        "d435i", cache.update,
        d435i_constructor=D435iFake,
        external_constructor=ExternalFake,
    )
    assert isinstance(stream, D435iFake)
    assert constructed == [("d435i", cache.update)]

    stream = start_selected_camera(
        "external", cache.update,
        d435i_constructor=D435iFake,
        external_constructor=ExternalFake,
    )
    assert isinstance(stream, ExternalFake)
    assert constructed[-1] == ("external", cache.update)

    try:
        start_selected_camera("unknown", cache.update,
                              d435i_constructor=D435iFake,
                              external_constructor=ExternalFake)
    except ValueError as exc:
        assert "unknown camera" in str(exc)
    else:
        raise AssertionError("unknown camera mode was accepted")


def main():
    test_latest_cache_keeps_a_private_latest_rgb_frame()
    test_capture_saves_sharp_stationary_checkerboard_once()
    test_capture_rejects_bad_quality_or_unsynchronised_inputs()
    test_selected_camera_factory_constructs_only_the_requested_stream()
    print("PASS calibration capture contracts")


if __name__ == "__main__":
    main()
