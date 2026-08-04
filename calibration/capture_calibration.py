"""Non-blocking checkerboard sample capture primitives for calibration."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import json
import os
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
    """Return all 11×8 checkerboard corners in RGB pixels, if visible."""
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


class CalibrationPreview:
    """Independent selected-camera preview; never participates in teleop keys."""

    def __init__(self, cache: LatestFrameCache, capture: "CalibrationCapture"):
        self.cache, self.capture = cache, capture
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="calibration-preview")
        self._thread.start()

    def _run(self) -> None:
        try:
            cv2.namedWindow("Calibration preview", cv2.WINDOW_NORMAL)
            while not self._stop.is_set():
                frame = self.cache.latest()
                if frame is not None:
                    image = cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR)
                    corners = detect_checkerboard(frame["rgb"])
                    label = ("checkerboard OK" if corners is not None
                             else "checkerboard not found")
                    color = (0, 220, 0) if corners is not None else (0, 0, 255)
                    cv2.putText(image, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                0.75, color, 2)
                    cv2.putText(image, "terminal: s=save, q=quit", (12, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
                    cv2.imshow("Calibration preview", image)
                    cv2.waitKey(1)
                self._stop.wait(0.03)
        except Exception as exc:
            print(f"[Calibration] Preview disabled: {exc}", file=sys.stderr)
        finally:
            try: cv2.destroyWindow("Calibration preview")
            except Exception: pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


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
        max_frame_age_ns: int = 500_000_000,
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
        if not isinstance(state, Mapping):
            return "rejected: invalid state"
        q_rad = _finite_vector(state, "q_rad")
        qd_rad_s = _finite_vector(state, "qd_rad_s")
        state_timestamp = _timestamp(state.get("host_timestamp_ns"))
        frame_timestamp = _timestamp(frame["host_timestamp_ns"])
        if (q_rad is None or qd_rad_s is None
                or state_timestamp is None or frame_timestamp is None):
            return "rejected: invalid state"
        # Camera runs at 30 Hz while HardwareStateSampler runs at 20 Hz.
        # A valid RTDE snapshot may therefore naturally precede the image;
        # only reject a *large* two-way timestamp skew.
        if abs(state_timestamp - frame_timestamp) > self.max_frame_age_ns:
            return "rejected: stale state"
        if float(np.max(np.abs(qd_rad_s))) > self.max_joint_speed:
            return "rejected: moving"

        path = self.writer.write_sample(rgb, {
            "q_rad": q_rad,
            "qd_rad_s": qd_rad_s,
            "host_timestamp_ns": state_timestamp,
        })
        return f"saved: {path.as_posix()} (sample {path.stem})"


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
    parser.add_argument("--resume", action="store_true",
                        help="append samples to an existing matching session")
    parser.add_argument(
        "--use-gripper", action="store_true",
        help="allow GELLO J6 to command the real gripper (disabled by default)",
    )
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
    preview = None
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
        if preview is not None:
            preview.stop()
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
        # Calibration needs only joint feedback.  Keeping the gripper out of
        # this teleop loop preserves a manually clamped checkerboard and
        # prevents GELLO J6 from opening it during WAITING.
        teleop = GelloTeleop(target="mirror", use_gripper=args.use_gripper)
        teleop.connect_backend()
        teleop.connect_gello()

        frame_cache = LatestFrameCache()
        stream = start_selected_camera(args.camera, frame_cache.update)
        camera_metadata = stream.start()
        writer = (CalibrationSessionWriter.open_existing(
            args.output, mode=args.mode, camera=args.camera)
            if args.resume else CalibrationSessionWriter.create(
                args.output, mode=args.mode, camera=args.camera,
                camera_metadata=camera_metadata))
        capture = CalibrationCapture(
            writer,
            min_sharpness=20.0,
            max_joint_speed=0.02,
            frame_cache=frame_cache,
        )
        preview = CalibrationPreview(frame_cache, capture)
        preview.start()
        state_sampler = HardwareStateSampler(
            teleop.backend.robot,
            teleop.backend.gripper,
        )
        state_sampler.start()

        def handle_key(keycode: int) -> None:
            if keycode in (83, 115):  # S / s
                capture.request_save()

        def terminal_commands() -> None:
            print("[Calibration] Terminal commands: s = save sample, q = quit")
            for line in sys.stdin:
                command = line.strip().lower()
                if command == "s":
                    capture.request_save()
                elif command == "q":
                    # Raise the same orderly shutdown path as Ctrl+C in the
                    # teleop loop; no direct robot command is issued here.
                    os.kill(os.getpid(), 2)
                    return

        threading.Thread(target=terminal_commands, daemon=True,
                         name="calibration-terminal").start()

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
