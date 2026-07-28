"""Non-blocking checkerboard sample capture primitives for calibration."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from calibration.common import (
    CHECKERBOARD_INNER_CORNERS,
    CalibrationSessionWriter,
    validate_mode_camera,
)


def detect_checkerboard(rgb: np.ndarray) -> np.ndarray | None:
    """Return the 108 checkerboard corners in RGB pixels, if all are visible."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, CHECKERBOARD_INNER_CORNERS)
    if not found:
        return None
    return corners.reshape(-1, 2)


def blur_score(rgb: np.ndarray) -> float:
    """Return Laplacian variance, where higher values indicate sharper detail."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class LatestFrameCache:
    """Hold only a private copy of the most recent selected-camera RGB frame."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: dict[str, Any] | None = None

    def update(self, frame: Mapping[str, Any]) -> None:
        """Copy the latest RGB/timestamp pair without retaining auxiliary data."""
        rgb = np.asarray(frame["rgb"])
        timestamp = frame["host_timestamp_ns"]
        cached = {"rgb": rgb.copy(), "host_timestamp_ns": timestamp}
        with self._lock:
            self._frame = cached

    def latest(self) -> dict[str, Any] | None:
        """Return a private snapshot so capture never races a camera callback."""
        with self._lock:
            if self._frame is None:
                return None
            return {
                "rgb": self._frame["rgb"].copy(),
                "host_timestamp_ns": self._frame["host_timestamp_ns"],
            }


def _finite_vector(state: Mapping[str, Any], name: str) -> np.ndarray | None:
    try:
        value = np.asarray(state[name], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None
    if value.shape != (6,) or not np.isfinite(value).all():
        return None
    return value


def _timestamp(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        timestamp = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return timestamp if timestamp >= 0 else None


class CalibrationCapture:
    """Turn an explicit save request into at most one validated session sample."""

    def __init__(
        self,
        writer: CalibrationSessionWriter,
        *,
        min_sharpness: float,
        max_joint_speed: float,
        frame_cache: LatestFrameCache | None = None,
        max_frame_age_ns: int = 1_000_000_000,
    ) -> None:
        self.writer = writer
        self.min_sharpness = float(min_sharpness)
        self.max_joint_speed = float(max_joint_speed)
        self.frame_cache = LatestFrameCache() if frame_cache is None else frame_cache
        self.max_frame_age_ns = int(max_frame_age_ns)
        self._save_requested = threading.Event()

    def update_frame(self, frame: Mapping[str, Any]) -> None:
        """Receive a selected-camera frame quickly from its worker callback."""
        self.frame_cache.update(frame)

    def request_save(self) -> None:
        """Signal a save for later processing; safe for a viewer key callback."""
        self._save_requested.set()

    def consume_save_request(self, state: Mapping[str, Any] | None) -> str:
        """Validate one pending request and publish a complete image/sample pair."""
        if not self._save_requested.is_set():
            return "no save requested"
        self._save_requested.clear()

        frame = self.frame_cache.latest()
        if frame is None:
            return "rejected: no frame"
        rgb = frame["rgb"]
        try:
            corners = detect_checkerboard(rgb)
        except cv2.error:
            return "rejected: invalid frame"
        if corners is None or corners.shape != (np.prod(CHECKERBOARD_INNER_CORNERS), 2):
            return "rejected: checkerboard not found"
        try:
            sharpness = blur_score(rgb)
        except cv2.error:
            return "rejected: invalid frame"
        if sharpness < self.min_sharpness:
            return "rejected: blurry"

        if not isinstance(state, Mapping):
            return "rejected: invalid state"
        q_rad = _finite_vector(state, "q_rad")
        qd_rad_s = _finite_vector(state, "qd_rad_s")
        tcp_pose = _finite_vector(state, "tcp_pose")
        state_timestamp = _timestamp(state.get("host_timestamp_ns"))
        frame_timestamp = _timestamp(frame["host_timestamp_ns"])
        if (q_rad is None or qd_rad_s is None or tcp_pose is None
                or state_timestamp is None or frame_timestamp is None):
            return "rejected: invalid state"
        if state_timestamp < frame_timestamp:
            return "rejected: stale state"
        if state_timestamp - frame_timestamp > self.max_frame_age_ns:
            return "rejected: stale frame"
        if float(np.max(np.abs(qd_rad_s))) > self.max_joint_speed:
            return "rejected: moving"

        self.writer.write_sample(rgb, {
            "q_rad": q_rad,
            "qd_rad_s": qd_rad_s,
            "tcp_pose": tcp_pose,
            "host_timestamp_ns": state_timestamp,
            "corners": corners,
        })
        return "saved"


def start_selected_camera(
    camera: str,
    on_frame: Callable[[Mapping[str, Any]], None],
    *,
    d435i_constructor: Callable[[Callable[[Mapping[str, Any]], None]], Any] | None = None,
    external_constructor: Callable[[Callable[[Mapping[str, Any]], None]], Any] | None = None,
) -> Any:
    """Construct only the requested stream; the caller controls its lifecycle."""
    if camera == "d435i":
        if d435i_constructor is None:
            from data_collection.realsense_d435i import D435iStream
            d435i_constructor = D435iStream
        return d435i_constructor(on_frame)
    if camera == "external":
        if external_constructor is None:
            from data_collection.external_camera import ExternalCameraStream
            external_constructor = ExternalCameraStream
        return external_constructor(on_frame)
    raise ValueError(f"unknown camera: {camera}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Capture checkerboard samples during GELLO teleoperation",
    )
    parser.add_argument(
        "--mode",
        choices=("eye-in-hand", "eye-to-hand"),
        required=True,
    )
    parser.add_argument(
        "--camera",
        choices=("d435i", "external"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def finalize_session(writer: CalibrationSessionWriter) -> None:
    """Atomically mark a capture session complete after all producers stop."""
    manifest_path = writer.root / "session.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["ended_at_ns"] = time.time_ns()
    temporary = manifest_path.with_name(
        f".{manifest_path.name}.{uuid4().hex}.tmp"
    )
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(manifest_path)


def _close_before_run(teleop: Any) -> None:
    """Release connections when setup fails before run() owns shutdown."""
    try:
        teleop.backend.close()
    except Exception as exc:
        print(f"[Calibration] Backend cleanup failed: {exc}", file=sys.stderr)
    if getattr(teleop, "gello_connected", False):
        try:
            teleop.gello.disconnect()
        except Exception as exc:
            print(f"[Calibration] GELLO cleanup failed: {exc}", file=sys.stderr)


def main(argv=None):
    args = parse_args(argv)
    try:
        validate_mode_camera(args.mode, args.camera)
    except ValueError as exc:
        print(f"[Calibration] {exc}", file=sys.stderr)
        return 2

    from data_collection.recorder import HardwareStateSampler
    from teleop.gello_teleop import GelloTeleop

    teleop = None
    stream = None
    state_sampler = None
    writer = None
    run_called = False
    capture_cleanup_complete = False
    status = 0

    def stop_capture_resources() -> None:
        nonlocal capture_cleanup_complete, status
        if capture_cleanup_complete:
            return
        capture_cleanup_complete = True
        if stream is not None:
            try:
                stream.stop()
            except Exception as exc:
                status = 1
                print(f"[Calibration] Camera cleanup failed: {exc}",
                      file=sys.stderr)
        if state_sampler is not None:
            try:
                state_sampler.stop()
            except Exception as exc:
                status = 1
                print(f"[Calibration] Sampler cleanup failed: {exc}",
                      file=sys.stderr)
        if writer is not None:
            try:
                finalize_session(writer)
            except Exception as exc:
                status = 1
                print(f"[Calibration] Session finalization failed: {exc}",
                      file=sys.stderr)

    try:
        teleop = GelloTeleop(target="mirror")
        teleop.connect_backend()
        teleop.connect_gello()

        frame_cache = LatestFrameCache()
        stream = start_selected_camera(args.camera, frame_cache.update)
        camera_metadata = stream.start()
        writer = CalibrationSessionWriter.create(
            args.output,
            mode=args.mode,
            camera=args.camera,
            camera_metadata=camera_metadata,
        )
        capture = CalibrationCapture(
            writer,
            min_sharpness=20.0,
            max_joint_speed=0.02,
            frame_cache=frame_cache,
        )
        state_sampler = HardwareStateSampler(
            teleop.backend.robot,
            teleop.backend.gripper,
        )
        state_sampler.start()

        def handle_key(keycode: int) -> None:
            if keycode in (83, 115):  # S / s
                capture.request_save()

        def handle_tick(state: dict[str, Any]) -> None:
            del state
            result = capture.consume_save_request(
                state_sampler.snapshot()[0]
            )
            if result != "no save requested":
                print(f"[Calibration] {result}")

        run_called = True
        teleop.run(
            auxiliary_key_handler=handle_key,
            auxiliary_tick_handler=handle_tick,
            auxiliary_shutdown_handler=stop_capture_resources,
        )
    except Exception as exc:
        status = 1
        print(f"[Calibration] Capture failed: {exc}", file=sys.stderr)
    finally:
        stop_capture_resources()
        if teleop is not None and not run_called:
            _close_before_run(teleop)
    return status


if __name__ == "__main__":
    sys.exit(main())
