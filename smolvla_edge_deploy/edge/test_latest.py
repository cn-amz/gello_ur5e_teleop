"""Offline contracts for paired RGB observations."""

from pathlib import Path
import sys

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from smolvla_edge_deploy.edge.autonomy_types import CameraFrame, SensorNotReady
from smolvla_edge_deploy.edge.latest import LatestCameraPair


def test_snapshot_preserves_wrist_cam1_and_external_cam2_order():
    store = LatestCameraPair(
        max_age_ns=100_000_000,
        max_skew_ns=50_000_000,
        frame_shape=(2, 2, 3),
    )
    store.update_cam1(CameraFrame(np.full((2, 2, 3), 1, np.uint8), 1_000))
    store.update_cam2(CameraFrame(np.full((2, 2, 3), 2, np.uint8), 1_010))
    observation = store.snapshot(np.zeros(7, np.float32), now_ns=2_000)
    assert observation.cam1.rgb[0, 0, 0] == 1
    assert observation.cam2.rgb[0, 0, 0] == 2
    assert observation.state.dtype == np.float32


def test_snapshot_rejects_skewed_frames():
    store = LatestCameraPair(max_age_ns=100, max_skew_ns=50, frame_shape=(1, 1, 3))
    store.update_cam1(CameraFrame(np.zeros((1, 1, 3), np.uint8), 0))
    store.update_cam2(CameraFrame(np.zeros((1, 1, 3), np.uint8), 100))
    try:
        store.snapshot(np.zeros(7, np.float32), now_ns=100)
    except SensorNotReady as exc:
        assert "skew" in str(exc)
    else:
        raise AssertionError("skewed frames must be rejected")


def test_snapshot_rejects_expired_frame_and_bad_state():
    store = LatestCameraPair(max_age_ns=100, max_skew_ns=50, frame_shape=(1, 1, 3))
    frame = CameraFrame(np.zeros((1, 1, 3), np.uint8), 0)
    store.update_cam1(frame)
    store.update_cam2(frame)
    for state, now_ns, label in ((np.zeros(7, np.float32), 101, "age"),
                                 (np.zeros(6, np.float32), 1, "state")):
        try:
            store.snapshot(state, now_ns=now_ns)
        except SensorNotReady as exc:
            assert label in str(exc)
        else:
            raise AssertionError(f"{label} must be rejected")


if __name__ == "__main__":
    test_snapshot_preserves_wrist_cam1_and_external_cam2_order()
    test_snapshot_rejects_skewed_frames()
    test_snapshot_rejects_expired_frame_and_bad_state()
    print("PASS latest paired camera observations")
