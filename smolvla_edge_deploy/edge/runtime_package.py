"""Bounded asynchronous writers for standalone edge runtime packages."""

from __future__ import annotations

import json
from pathlib import Path
import queue
import threading
import time
from typing import Any

import numpy as np

from smolvla_edge_deploy.edge.autonomy_types import InferenceResult


INFERENCE_FIELDS = (
    "request_id",
    "observed_ns",
    "requested_ns",
    "cam1_captured_ns",
    "cam2_captured_ns",
    "started_ns",
    "finished_ns",
    "dispatch_ns",
    "input_state",
    "raw_action_chunk",
    "fixed_diffusion_noise_seed",
    "fixed_diffusion_noise_seed_valid",
    "image_enqueued",
)

CONTROL_FIELDS = (
    "event_type",
    "monotonic_ns",
    "action_time_ns",
    "block_id",
    "outgoing_block_id",
    "blend_weight",
    "raw_action",
    "joint_target",
    "outgoing_joint_target",
    "incoming_joint_target",
    "blended_joint_target",
    "filtered_joint_target",
    "measured_q",
    "measured_dq",
    "gripper_ctrl",
    "backend_ok",
    "would_send",
)

_CONTROL_EVENT_TYPES = {"dispatch", "servo_hold_dispatch", "hold"}
_JPEG_QUALITY = 80
_STOP = object()


def _int_or_default(value: Any) -> int:
    return -1 if value is None else int(value)


def _float_or_nan(value: Any) -> float:
    return np.nan if value is None else float(value)


def _fixed_float_array(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    if value is None:
        return np.full(shape, np.nan, dtype=np.float32)
    array = np.asarray(value, dtype=np.float32)
    if array.size != int(np.prod(shape)):
        raise ValueError(f"expected {shape}, got {array.shape}")
    return array.reshape(shape).copy()


class RuntimePackageRecorder:
    """Write inference and control records without blocking control hot paths."""

    def __init__(
        self,
        root: Path,
        manifest: dict[str, Any],
        max_events: int = 4096,
    ) -> None:
        self.root = Path(root)
        self.manifest = dict(manifest)
        self.path: Path | None = None
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_events)
        self._thread: threading.Thread | None = None
        self.thread_started = False
        self.dropped_events = 0
        self.write_errors = 0
        self.close_error: str | None = None
        self._inference_rows: list[dict[str, Any]] = []
        self._control_rows: list[dict[str, Any]] = []

    def start(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / f"run_{time.time_ns()}"
        self.path.mkdir(exist_ok=False)
        (self.path / "frames" / "cam1").mkdir(parents=True)
        (self.path / "frames" / "cam2").mkdir(parents=True)
        (self.path / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2) + "\n"
        )
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="smolvla-runtime-package",
        )
        self._thread.start()
        self.thread_started = True
        return self.path

    def record_inference(
        self,
        result: InferenceResult,
        *,
        dispatch_ns: int,
        image_enqueued: bool,
    ) -> None:
        payload = {
            "request_id": result.request_id,
            "observed_ns": result.observed_ns,
            "requested_ns": result.requested_ns,
            "cam1_captured_ns": result.cam1_captured_ns,
            "cam2_captured_ns": result.cam2_captured_ns,
            "started_ns": result.started_ns,
            "finished_ns": result.finished_ns,
            "dispatch_ns": dispatch_ns,
            "input_state": (
                None
                if result.input_state is None
                else np.asarray(result.input_state, dtype=np.float32).copy()
            ),
            "raw_action_chunk": np.asarray(result.chunk, dtype=np.float32).copy(),
            "fixed_diffusion_noise_seed": result.fixed_diffusion_noise_seed,
            "image_enqueued": bool(image_enqueued),
        }
        try:
            self._queue.put_nowait(("inference", payload))
        except queue.Full:
            self.dropped_events += 1

    def record_event(self, event: dict[str, Any]) -> None:
        payload = dict(event)
        try:
            self._queue.put_nowait(("event", payload))
        except queue.Full:
            self.dropped_events += 1

    def close(self, reason: str) -> None:
        if self._thread is not None:
            self._queue.put(("stop", _STOP))
            self._thread.join()

        close_errors: list[str] = []
        try:
            self._write_npz("inference.npz", self._inference_arrays())
        except (OSError, TypeError, ValueError) as exc:
            close_errors.append(f"inference.npz: {exc}")
        try:
            self._write_npz("control.npz", self._control_arrays())
        except (OSError, TypeError, ValueError) as exc:
            close_errors.append(f"control.npz: {exc}")

        self.close_error = "; ".join(close_errors) or None
        summary = {
            "reason": reason,
            "inference_records": len(self._inference_rows),
            "control_records": len(self._control_rows),
            "dropped_events": self.dropped_events,
            "write_errors": self.write_errors,
            "close_error_count": len(close_errors),
            "close_error": self.close_error,
        }
        try:
            self._require_path().joinpath("summary.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
        except (OSError, TypeError, ValueError) as exc:
            close_errors.append(f"summary.json: {exc}")
            self.close_error = "; ".join(close_errors)

    def _run(self) -> None:
        event_file = None
        try:
            event_file = self._require_path().joinpath("events.jsonl").open("a")
        except (OSError, TypeError, ValueError):
            self.write_errors += 1

        try:
            while True:
                kind, payload = self._queue.get()
                try:
                    if kind == "stop":
                        return
                    if kind == "inference":
                        self._inference_rows.append(self._inference_row(payload))
                    elif kind == "event":
                        if event_file is None:
                            raise OSError("events.jsonl is unavailable")
                        event_file.write(json.dumps(payload) + "\n")
                        event_file.flush()
                        if payload.get("event") in _CONTROL_EVENT_TYPES:
                            self._control_rows.append(self._control_row(payload))
                except (OSError, TypeError, ValueError):
                    self.write_errors += 1
                finally:
                    self._queue.task_done()
        finally:
            if event_file is not None:
                try:
                    event_file.close()
                except OSError:
                    self.write_errors += 1

    def _inference_row(self, payload: dict[str, Any]) -> dict[str, Any]:
        seed = payload.get("fixed_diffusion_noise_seed")
        return {
            "request_id": _int_or_default(payload.get("request_id")),
            "observed_ns": _int_or_default(payload.get("observed_ns")),
            "requested_ns": _int_or_default(payload.get("requested_ns")),
            "cam1_captured_ns": _int_or_default(payload.get("cam1_captured_ns")),
            "cam2_captured_ns": _int_or_default(payload.get("cam2_captured_ns")),
            "started_ns": _int_or_default(payload.get("started_ns")),
            "finished_ns": _int_or_default(payload.get("finished_ns")),
            "dispatch_ns": _int_or_default(payload.get("dispatch_ns")),
            "input_state": _fixed_float_array(payload.get("input_state"), (7,)),
            "raw_action_chunk": _fixed_float_array(
                payload.get("raw_action_chunk"), (50, 7)
            ),
            "fixed_diffusion_noise_seed": _int_or_default(seed),
            "fixed_diffusion_noise_seed_valid": seed is not None,
            "image_enqueued": bool(payload.get("image_enqueued", False)),
        }

    def _control_row(self, event: dict[str, Any]) -> dict[str, Any]:
        return {
            "event_type": str(event.get("event", "")),
            "monotonic_ns": _int_or_default(event.get("monotonic_ns")),
            "action_time_ns": _int_or_default(event.get("action_time_ns")),
            "block_id": _int_or_default(event.get("block_id")),
            "outgoing_block_id": _int_or_default(event.get("outgoing_block_id")),
            "blend_weight": _float_or_nan(event.get("blend_weight")),
            "raw_action": _fixed_float_array(event.get("raw_action"), (7,)),
            "joint_target": _fixed_float_array(event.get("joint_target"), (6,)),
            "outgoing_joint_target": _fixed_float_array(
                event.get("outgoing_joint_target"), (6,)
            ),
            "incoming_joint_target": _fixed_float_array(
                event.get("incoming_joint_target"), (6,)
            ),
            "blended_joint_target": _fixed_float_array(
                event.get("blended_joint_target"), (6,)
            ),
            "filtered_joint_target": _fixed_float_array(
                event.get("filtered_joint_target"), (6,)
            ),
            "measured_q": _fixed_float_array(event.get("measured_q"), (6,)),
            "measured_dq": _fixed_float_array(event.get("measured_dq"), (6,)),
            "gripper_ctrl": _float_or_nan(event.get("gripper_ctrl")),
            "backend_ok": bool(event.get("backend_ok", False)),
            "would_send": bool(event.get("would_send", False)),
        }

    def _inference_arrays(self) -> dict[str, np.ndarray]:
        scalar_ints = {
            "request_id", "observed_ns", "requested_ns", "cam1_captured_ns",
            "cam2_captured_ns", "started_ns", "finished_ns", "dispatch_ns",
            "fixed_diffusion_noise_seed",
        }
        bools = {"fixed_diffusion_noise_seed_valid", "image_enqueued"}
        shapes = {"input_state": (7,), "raw_action_chunk": (50, 7)}
        return self._rows_to_arrays(
            self._inference_rows, INFERENCE_FIELDS, scalar_ints, bools, shapes
        )

    def _control_arrays(self) -> dict[str, np.ndarray]:
        scalar_ints = {
            "monotonic_ns", "action_time_ns", "block_id", "outgoing_block_id"
        }
        bools = {"backend_ok", "would_send"}
        shapes = {
            "raw_action": (7,),
            "joint_target": (6,),
            "outgoing_joint_target": (6,),
            "incoming_joint_target": (6,),
            "blended_joint_target": (6,),
            "filtered_joint_target": (6,),
            "measured_q": (6,),
            "measured_dq": (6,),
        }
        return self._rows_to_arrays(
            self._control_rows, CONTROL_FIELDS, scalar_ints, bools, shapes
        )

    @staticmethod
    def _rows_to_arrays(
        rows: list[dict[str, Any]],
        fields: tuple[str, ...],
        scalar_ints: set[str],
        bools: set[str],
        shapes: dict[str, tuple[int, ...]],
    ) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {}
        for field in fields:
            if field in shapes:
                if rows:
                    arrays[field] = np.stack([row[field] for row in rows])
                else:
                    arrays[field] = np.empty((0, *shapes[field]), dtype=np.float32)
            elif field in scalar_ints:
                arrays[field] = np.asarray([row[field] for row in rows], dtype=np.int64)
            elif field in bools:
                arrays[field] = np.asarray([row[field] for row in rows], dtype=np.bool_)
            elif field == "event_type":
                arrays[field] = np.asarray([row[field] for row in rows], dtype=np.str_)
            else:
                arrays[field] = np.asarray([row[field] for row in rows], dtype=np.float32)
        return arrays

    def _write_npz(self, filename: str, arrays: dict[str, np.ndarray]) -> None:
        path = self._require_path() / filename
        temporary = path.with_name(f".{filename}.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        temporary.replace(path)

    def _require_path(self) -> Path:
        if self.path is None:
            raise ValueError("runtime package recorder has not been started")
        return self.path


class InferenceImageRecorder:
    """Encode inference snapshots to JPEG on a bounded background worker."""

    def __init__(
        self,
        package_path: Path,
        max_pairs: int = 8,
        jpeg_quality: int = 80,
    ) -> None:
        self.package_path = Path(package_path)
        if jpeg_quality != _JPEG_QUALITY:
            raise ValueError("runtime package JPEG quality must be 80")
        self.jpeg_quality = _JPEG_QUALITY
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_pairs)
        self._thread: threading.Thread | None = None
        self._cv2: Any = None
        self.enqueued_pairs = 0
        self.dropped_pairs = 0
        self.written_pairs = 0
        self.failed_pairs = 0
        self.close_error: str | None = None

    def start(self) -> None:
        import cv2

        for camera in ("cam1", "cam2"):
            directory = self.package_path / "frames" / camera
            if not directory.is_dir():
                raise FileNotFoundError(f"missing frame directory: {directory}")
        self._cv2 = cv2
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="smolvla-inference-images",
        )
        self._thread.start()

    def offer(self, request_id: int, cam1_rgb: np.ndarray, cam2_rgb: np.ndarray) -> bool:
        try:
            self._queue.put_nowait((int(request_id), cam1_rgb, cam2_rgb))
            self.enqueued_pairs += 1
            return True
        except queue.Full:
            self.dropped_pairs += 1
            return False

    def close(self) -> None:
        if self._thread is None:
            return
        self._queue.put(_STOP)
        self._thread.join()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _STOP:
                    break
                request_id, cam1_rgb, cam2_rgb = item
                try:
                    self._write_pair(request_id, cam1_rgb, cam2_rgb)
                    self.written_pairs += 1
                except Exception:
                    self.failed_pairs += 1
            finally:
                self._queue.task_done()

        summary = {
            "enqueued_pairs": self.enqueued_pairs,
            "dropped_pairs": self.dropped_pairs,
            "written_pairs": self.written_pairs,
            "failed_pairs": self.failed_pairs,
            "jpeg_quality": self.jpeg_quality,
        }
        try:
            self.package_path.joinpath("image_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
        except (OSError, TypeError, ValueError) as exc:
            self.close_error = str(exc)

    def _write_pair(
        self,
        request_id: int,
        cam1_rgb: np.ndarray,
        cam2_rgb: np.ndarray,
    ) -> None:
        for camera, rgb in (("cam1", cam1_rgb), ("cam2", cam2_rgb)):
            bgr = self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2BGR)
            encoded_ok, encoded = self._cv2.imencode(
                ".jpg",
                bgr,
                [self._cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
            )
            if not encoded_ok:
                raise ValueError(f"JPEG encoding failed for {camera}")
            destination = self.package_path / "frames" / camera / f"{request_id}.jpg"
            temporary = destination.with_name(f".{request_id}.jpg.tmp")
            temporary.write_bytes(encoded.tobytes())
            temporary.replace(destination)
