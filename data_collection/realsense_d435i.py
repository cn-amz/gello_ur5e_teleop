"""Asynchronous Intel RealSense D435i RGB-D (+ optional IMU) reader.

This module deliberately has no import-time dependency on ``pyrealsense2``.
The teleoperation process must remain usable when the camera is absent.
"""

import threading
import time

import numpy as np


class D435iStream:
    """Read D435i frames on a worker thread and hand them to ``on_frame``.

    The callback receives a dictionary containing lossless ``rgb`` (uint8),
    aligned ``depth`` (uint16), device and host timestamps, and calibration.
    It must return quickly; ``SessionRecorder`` only enqueues the data.
    """

    def __init__(self, on_frame, width=640, height=480, fps=30,
                 enable_imu=True):
        self.on_frame = on_frame
        self.width = width
        self.height = height
        self.fps = fps
        self.enable_imu = enable_imu
        self.pipeline = None
        self.profile = None
        self._align = None
        self._thread = None
        self._stop = threading.Event()
        self._latest_imu = {"accel": None, "gyro": None}
        self._imu_lock = threading.Lock()
        self._calibration = None

    @staticmethod
    def _intrinsics(profile):
        i = profile.as_video_stream_profile().get_intrinsics()
        return {"width": i.width, "height": i.height, "fx": i.fx,
                "fy": i.fy, "ppx": i.ppx, "ppy": i.ppy,
                "model": str(i.model), "coeffs": list(i.coeffs)}

    def start(self):
        """Open the camera and start capture. Raises a clear error if absent."""
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise ImportError(
                "pyrealsense2 is required for D435i recording. Install it in "
                "the smolvla_ur5e environment, then rerun "
                "python -m teleop.real.check_hardware.") from exc

        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, self.width, self.height,
                          rs.format.rgb8, self.fps)
        cfg.enable_stream(rs.stream.depth, self.width, self.height,
                          rs.format.z16, self.fps)
        # D435i's IMU is useful for later wrist-motion compensation. Some
        # firmware / USB combinations do not expose it, so RGB-D remains the
        # minimum viable capture path if enabling it fails.
        if self.enable_imu:
            # This unit's firmware advertises accel at 100/200/400 Hz and
            # gyro at 200/400 Hz.  250 Hz (a common but unsupported example
            # setting) makes librealsense reject the *entire* stream set.
            cfg.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, 200)
            cfg.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, 200)
        try:
            self.profile = self.pipeline.start(cfg)
        except RuntimeError as exc:
            if not self.enable_imu:
                raise
            self.pipeline = rs.pipeline()
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, self.width, self.height,
                              rs.format.rgb8, self.fps)
            cfg.enable_stream(rs.stream.depth, self.width, self.height,
                              rs.format.z16, self.fps)
            self.profile = self.pipeline.start(cfg)
            self.enable_imu = False
            print("[D435i] IMU stream unavailable; continuing with RGB-D only: "
                  f"{exc}")

        self._align = rs.align(rs.stream.color)
        color = self.profile.get_stream(rs.stream.color)
        depth = self.profile.get_stream(rs.stream.depth)
        sensor = self.profile.get_device().first_depth_sensor()
        self._calibration = {
            "color": self._intrinsics(color), "depth": self._intrinsics(depth),
            "depth_scale_m": float(sensor.get_depth_scale()),
            "depth_aligned_to": "color",
            "imu_enabled": self.enable_imu,
        }
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="d435i-capture")
        self._thread.start()
        print(f"[D435i] Capturing RGB-D {self.width}x{self.height}@{self.fps}")
        return self._calibration.copy()

    def _record_imu(self, frames, rs):
        for frame in frames:
            if not frame.is_motion_frame():
                continue
            motion = frame.as_motion_frame().get_motion_data()
            stream = frame.get_profile().stream_type()
            key = "accel" if stream == rs.stream.accel else "gyro"
            if key in self._latest_imu:
                self._latest_imu[key] = {
                    "xyz": [motion.x, motion.y, motion.z],
                    "device_timestamp_ms": frame.get_timestamp(),
                }

    def _run(self):
        import pyrealsense2 as rs
        while not self._stop.is_set():
            try:
                frames = self.pipeline.wait_for_frames(1000)
                with self._imu_lock:
                    self._record_imu(frames, rs)
                aligned = self._align.process(frames)
                color = aligned.get_color_frame()
                depth = aligned.get_depth_frame()
                if not color or not depth:
                    continue
                with self._imu_lock:
                    imu = {k: (None if v is None else dict(v))
                           for k, v in self._latest_imu.items()}
                self.on_frame({
                    "host_timestamp_ns": time.time_ns(),
                    "device_timestamp_ms": color.get_timestamp(),
                    "frame_number": color.get_frame_number(),
                    "rgb": np.asanyarray(color.get_data()).copy(),
                    "depth": np.asanyarray(depth.get_data()).copy(),
                    "imu": imu,
                    "calibration": self._calibration,
                })
            except RuntimeError as exc:
                if not self._stop.is_set():
                    print(f"[D435i] Frame read error: {exc}")
                    time.sleep(0.1)

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline = None
