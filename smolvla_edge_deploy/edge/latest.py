"""Thread-safe latest-frame cache for real dual-camera observations."""

import threading

import numpy as np

from .autonomy_types import CameraFrame, Observation, SensorNotReady


class LatestCameraPair:
    """Store only the latest wrist and external frame, never a backlog."""

    def __init__(self, max_age_ns, max_skew_ns, frame_shape=(480, 640, 3)):
        self.max_age_ns = int(max_age_ns)
        self.max_skew_ns = int(max_skew_ns)
        self.frame_shape = tuple(frame_shape)
        self._lock = threading.Lock()
        self._cam1 = None
        self._cam2 = None

    def update_cam1(self, frame):
        self._validate_frame(frame)
        with self._lock:
            self._cam1 = frame

    def update_cam2(self, frame):
        self._validate_frame(frame)
        with self._lock:
            self._cam2 = frame

    def snapshot(self, state, now_ns):
        with self._lock:
            cam1, cam2 = self._cam1, self._cam2
        if cam1 is None or cam2 is None:
            raise SensorNotReady("both camera frames are required")
        oldest_age = int(now_ns) - min(cam1.captured_ns, cam2.captured_ns)
        if oldest_age > self.max_age_ns:
            raise SensorNotReady(
                f"camera age {oldest_age} ns exceeds limit {self.max_age_ns} ns"
            )
        skew = abs(cam1.captured_ns - cam2.captured_ns)
        if skew > self.max_skew_ns:
            raise SensorNotReady(
                f"camera skew {skew} ns exceeds limit {self.max_skew_ns} ns"
            )
        robot_state = np.asarray(state, dtype=np.float32)
        if robot_state.shape != (7,) or not np.all(np.isfinite(robot_state)):
            raise SensorNotReady("state must be seven finite float values")
        return Observation(cam1, cam2, robot_state.copy(), int(now_ns))

    def _validate_frame(self, frame):
        if not isinstance(frame, CameraFrame):
            raise ValueError("frame must be a CameraFrame")
        if frame.rgb.shape != self.frame_shape:
            raise ValueError(
                f"camera RGB shape must be {self.frame_shape}, got {frame.rgb.shape}"
            )
