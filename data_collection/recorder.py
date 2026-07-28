"""Lossless, non-blocking raw-session writer for real teleoperation.

The first collection format is intentionally transparent rather than a
training-framework commitment: JSONL timestamps/state plus separate NPY RGB
and depth frames.  It can be inspected with only Python + NumPy and converted
later to LeRobot, RLDS, HDF5, or another final dataset layout without decoding
lossy images.
"""

import json
import os
from pathlib import Path
import queue
import threading
import time

import numpy as np


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


class SessionRecorder:
    """Persist control ticks and D435i frames without blocking teleop.

    ``record_tick`` is designed for the 50 Hz control loop: it snapshots the
    most recent state already available through RTDE and puts a small JSON
    payload onto a bounded queue. Disk congestion drops camera frames first,
    never blocks a motion command.
    """

    FORMAT_VERSION = 2

    def __init__(self, output_root, target, queue_size=180):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = Path(output_root).expanduser().resolve() / f"session_{stamp}"
        self.target = target
        # State events are tiny and must never be discarded behind images.
        # Camera frames get a bounded queue because they are the bulk data.
        self._event_queue = queue.SimpleQueue()
        self._camera_queue = queue.Queue(maxsize=queue_size)
        self._thread = None
        self._stop = threading.Event()
        self._events = None
        self._last_camera_ids = {"wrist_d435i": None, "external": None}
        self._camera_lock = threading.Lock()
        self._next_camera_id = 0
        self.camera_written = 0
        self.camera_dropped = 0
        self.tick_dropped = 0

    def start(self, metadata):
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "rgb").mkdir()
        (self.path / "depth").mkdir()
        (self.path / "external_rgb").mkdir()
        manifest = {"format": "gello_raw_v1", "format_version": self.FORMAT_VERSION,
                    "created_at_ns": time.time_ns(), "target": self.target,
                    "metadata": metadata}
        with (self.path / "session.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, default=_json_default)
        self._events = (self.path / "events.jsonl").open("w", encoding="utf-8")
        self._stop.clear()
        self._thread = threading.Thread(target=self._writer, daemon=True,
                                        name="teleop-recorder")
        self._thread.start()
        print(f"[Record] Raw session: {self.path}")

    def record_camera(self, frame):
        """Queue a camera frame from the D435i thread; never block it."""
        if self._thread is None:
            return
        with self._camera_lock:
            frame_id = self._next_camera_id
            self._next_camera_id += 1
        payload = dict(frame)
        payload["source"] = "wrist_d435i"
        payload["frame_id"] = frame_id
        try:
            self._camera_queue.put_nowait(payload)
            # A tick may legitimately reference a queued frame: IDs express
            # temporal association, while the camera_frame event records its
            # final path after disk write.
            with self._camera_lock:
                self._last_camera_ids["wrist_d435i"] = frame_id
        except queue.Full:
            self.camera_dropped += 1

    def record_external_camera(self, frame):
        """Queue an RGB frame from the fixed external camera."""
        if self._thread is None:
            return
        with self._camera_lock:
            frame_id = self._next_camera_id
            self._next_camera_id += 1
        payload = dict(frame)
        payload["source"] = "external"
        payload["frame_id"] = frame_id
        try:
            self._camera_queue.put_nowait(payload)
            with self._camera_lock:
                self._last_camera_ids["external"] = frame_id
        except queue.Full:
            self.camera_dropped += 1

    def record_tick(self, phase, gello_angles, requested_q, gripper_ctrl,
                    robot_state, gripper_state, engaged):
        if self._thread is None:
            return
        with self._camera_lock:
            camera_ids = dict(self._last_camera_ids)
        event = {
            "kind": "control_tick", "host_timestamp_ns": time.time_ns(),
            "phase": phase, "engaged": bool(engaged), "camera_frame_ids": camera_ids,
            "gello_q_rad": gello_angles,
            "requested_q_rad": requested_q,
            "gripper_ctrl_0_255": gripper_ctrl,
            "robot": robot_state, "gripper": gripper_state,
        }
        self._event_queue.put(event)

    def _writer(self):
        while (not self._stop.is_set() or not self._event_queue.empty()
               or not self._camera_queue.empty()):
            try:
                payload = self._event_queue.get_nowait()
                kind = "event"
            except queue.Empty:
                try:
                    payload = self._camera_queue.get(timeout=0.1)
                    kind = "camera"
                except queue.Empty:
                    continue
            if kind == "event":
                self._events.write(json.dumps(payload, default=_json_default) + "\n")
            else:
                frame_id = payload["frame_id"]
                source = payload.get("source", "wrist_d435i")
                rgb_dir = "external_rgb" if source == "external" else "rgb"
                np.save(self.path / rgb_dir / f"{frame_id:08d}.npy", payload["rgb"])
                if source == "wrist_d435i":
                    np.save(self.path / "depth" / f"{frame_id:08d}.npy", payload["depth"])
                event = {k: v for k, v in payload.items() if k not in ("rgb", "depth")}
                event["kind"] = f"{source}_frame"
                event["rgb_path"] = f"{rgb_dir}/{frame_id:08d}.npy"
                if source == "wrist_d435i":
                    event["depth_path"] = f"depth/{frame_id:08d}.npy"
                self._events.write(json.dumps(event, default=_json_default) + "\n")
                self.camera_written += 1
            self._events.flush()

    def close(self):
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=15.0)
        if self._thread.is_alive():
            print("[Record] Writer did not drain in 15s; remaining frames were not saved")
        self._events.close()
        self._thread = None
        summary = {"camera_written": self.camera_written,
                   "camera_dropped": self.camera_dropped,
                   "tick_dropped": self.tick_dropped,
                   "closed_at_ns": time.time_ns()}
        with (self.path / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("[Record] Saved %d camera frames (%d dropped), %d control ticks dropped" %
              (self.camera_written, self.camera_dropped, self.tick_dropped))


class HardwareStateSampler:
    """Read robot/gripper feedback off the motion-control thread.

    RTDE feedback is sampled at 20 Hz and the slower Modbus gripper feedback
    at 5 Hz. ``snapshot`` returns the most recent values plus their individual
    host timestamps, so later conversion can choose an interpolation policy.
    """

    def __init__(self, robot, gripper, robot_hz=20.0, gripper_hz=5.0):
        self.robot = robot
        self.gripper = gripper
        self.robot_period = 1.0 / robot_hz
        self.gripper_period = 1.0 / gripper_hz
        self._lock = threading.Lock()
        self._robot = None
        self._gripper = None
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="hardware-state-sampler")
        self._thread.start()

    def _run(self):
        next_gripper = 0.0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                state = {"host_timestamp_ns": time.time_ns(),
                         "q_rad": self.robot.get_joint_positions(),
                         "qd_rad_s": self.robot.get_joint_velocities(),
                         "tcp_pose": self.robot.get_tcp_pose()}
            except Exception as exc:
                state = {"host_timestamp_ns": time.time_ns(), "error": str(exc)}
            with self._lock:
                self._robot = state
            if self.gripper is not None and started >= next_gripper:
                next_gripper = started + self.gripper_period
                try:
                    grip = {"host_timestamp_ns": time.time_ns(),
                            "position_0_1000": self.gripper.get_position(),
                            "status": self.gripper.get_grip_status()}
                except Exception as exc:
                    grip = {"host_timestamp_ns": time.time_ns(), "error": str(exc)}
                with self._lock:
                    self._gripper = grip
            self._stop.wait(max(0.0, self.robot_period - (time.monotonic() - started)))

    def snapshot(self):
        with self._lock:
            return self._robot, self._gripper

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
