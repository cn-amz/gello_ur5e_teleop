"""Offline contract tests for the raw recorder (no camera or robot needed)."""

import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    from .recorder import SessionRecorder
except ImportError:
    from recorder import SessionRecorder


def main():
    root = Path(tempfile.mkdtemp(prefix="gello-recorder-"))
    try:
        recorder = SessionRecorder(root, target="mirror", queue_size=8)
        recorder.start({"test": True})
        recorder.record_camera({
            "host_timestamp_ns": 1, "device_timestamp_ms": 2.0,
            "frame_number": 3, "rgb": np.zeros((2, 3, 3), dtype=np.uint8),
            "depth": np.ones((2, 3), dtype=np.uint16), "imu": {},
            "calibration": {"depth_scale_m": 0.001},
        })
        recorder.record_external_camera({
            "host_timestamp_ns": 4, "rgb": np.full((2, 3, 3), 7, dtype=np.uint8),
            "device": "/dev/video-test",
        })
        recorder.record_tick("teleop", np.arange(7, dtype=np.float64),
                             np.arange(6, dtype=np.float64), 42.0,
                             {"q_rad": np.zeros(6)}, {"position_0_1000": 500},
                             True)
        time.sleep(0.15)
        recorder.close()

        session = next(root.iterdir())
        assert np.load(session / "rgb/00000000.npy").shape == (2, 3, 3)
        assert np.load(session / "depth/00000000.npy").dtype == np.uint16
        assert np.load(session / "external_rgb/00000001.npy").shape == (2, 3, 3)
        events = [json.loads(line) for line in
                  (session / "events.jsonl").read_text().splitlines()]
        assert {item["kind"] for item in events} == {
            "wrist_d435i_frame", "external_frame", "control_tick"}
        tick = next(item for item in events if item["kind"] == "control_tick")
        assert tick["gello_q_rad"] == list(range(7))
        assert tick["robot"]["q_rad"] == [0.0] * 6
        print("PASS recorder writes lossless frames and JSONL state")
    finally:
        shutil.rmtree(root)


if __name__ == "__main__":
    main()
