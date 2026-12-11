"""Spawned CUDA inference worker with latest-only IPC mailboxes."""

from dataclasses import dataclass
import multiprocessing as mp
from multiprocessing import shared_memory
import os
from pathlib import Path
import queue as stdlib_queue
import threading
import time
import traceback
from typing import Mapping

import numpy as np

from .autonomy_types import CameraFrame, InferenceRequest, InferenceResult, Observation
from .environment import cuda_child_environment, temporary_environment


_CHILD_LAUNCH_LOCK = threading.Lock()
_WORKER_SHUTDOWN_TIMEOUT_S = 2.0
_WORKER_TERMINATE_TIMEOUT_S = 1.0


@dataclass(frozen=True)
class InferenceWorkerShutdownStatus:
    """Parent-visible result of the worker's finite shutdown window."""

    timed_out: bool
    image_drain_complete: bool | None


class FixedDiffusionNoise:
    """One optional reproducible diffusion sample for a worker lifetime."""

    def __init__(self, seed, chunk, max_action_dim):
        self.seed = seed
        self._noise = None if seed is None else np.random.default_rng(seed).standard_normal(
            (1, chunk, max_action_dim), dtype=np.float32
        )

    def for_inference(self):
        return self._noise


@dataclass(frozen=True)
class SharedObservationDescriptor:
    """Spawn-safe names and synchronization primitives for one RGB pair."""

    cam1_name: str
    cam2_name: str
    state_name: str
    lock: object
    sequence: object
    cam1_captured_ns: object
    cam2_captured_ns: object
    observed_ns: object
    requested_ns: object
    request_id: object


class SharedObservationMailbox:
    """Latest-only full-frame mailbox with bounded parent-side copy time.

    Transferring a 1.8 MB RGB pair through ``Manager.Queue`` serializes it in
    the 50 Hz control process.  Instead, the parent copies each latest pair
    into shared memory only when its lock is immediately available; otherwise
    it drops that already-stale observation.  The CUDA child copies one
    coherent snapshot when it becomes free.  IPC itself is only a shared
    sequence number, never image payloads.
    """

    CAMERA_SHAPE = (480, 640, 3)
    STATE_SHAPE = (7,)

    def __init__(
        self,
        cam1_block,
        cam2_block,
        state_block,
        descriptor,
        *,
        owner,
    ):
        self._blocks = (cam1_block, cam2_block, state_block)
        self._descriptor = descriptor
        self._owner = owner
        self._closed = False
        self._cam1 = np.ndarray(self.CAMERA_SHAPE, dtype=np.uint8,
                                buffer=cam1_block.buf)
        self._cam2 = np.ndarray(self.CAMERA_SHAPE, dtype=np.uint8,
                                buffer=cam2_block.buf)
        self._state = np.ndarray(self.STATE_SHAPE, dtype=np.float32,
                                 buffer=state_block.buf)

    @classmethod
    def create(cls, context):
        cam_bytes = int(np.prod(cls.CAMERA_SHAPE, dtype=np.int64))
        state_bytes = int(
            np.prod(cls.STATE_SHAPE, dtype=np.int64)
            * np.dtype(np.float32).itemsize
        )
        blocks = []
        try:
            blocks = [
                shared_memory.SharedMemory(create=True, size=cam_bytes),
                shared_memory.SharedMemory(create=True, size=cam_bytes),
                shared_memory.SharedMemory(create=True, size=state_bytes),
            ]
            descriptor = SharedObservationDescriptor(
                cam1_name=blocks[0].name,
                cam2_name=blocks[1].name,
                state_name=blocks[2].name,
                lock=context.Lock(),
                sequence=context.Value("q", 0),
                cam1_captured_ns=context.Value("q", 0),
                cam2_captured_ns=context.Value("q", 0),
                observed_ns=context.Value("q", 0),
                requested_ns=context.Value("q", 0),
                request_id=context.Value("q", 0),
            )
            return cls(*blocks, descriptor, owner=True)
        except BaseException:
            for block in blocks:
                block.close()
                block.unlink()
            raise

    @classmethod
    def attach(cls, descriptor):
        return cls(
            shared_memory.SharedMemory(name=descriptor.cam1_name),
            shared_memory.SharedMemory(name=descriptor.cam2_name),
            shared_memory.SharedMemory(name=descriptor.state_name),
            descriptor,
            owner=False,
        )

    @property
    def descriptor(self):
        return self._descriptor

    def publish(self, request):
        """Copy a request if immediately available; return whether it was published."""
        if not isinstance(request, InferenceRequest):
            raise ValueError("request must be an InferenceRequest")
        observation = request.observation
        cam1 = np.asarray(observation.cam1.rgb)
        cam2 = np.asarray(observation.cam2.rgb)
        state = np.asarray(observation.state, dtype=np.float32)
        if cam1.shape != self.CAMERA_SHAPE or cam2.shape != self.CAMERA_SHAPE:
            raise ValueError(f"camera frames must have shape {self.CAMERA_SHAPE}")
        if cam1.dtype != np.uint8 or cam2.dtype != np.uint8:
            raise ValueError("camera frames must be uint8")
        if state.shape != self.STATE_SHAPE or not np.all(np.isfinite(state)):
            raise ValueError("state must be seven finite float values")
        # The 50 Hz RTDE parent must never wait behind a CUDA child copying
        # two RGB frames.  A later control tick will publish a newer frame.
        if not self._descriptor.lock.acquire(False):
            return False
        try:
            np.copyto(self._cam1, cam1)
            np.copyto(self._cam2, cam2)
            np.copyto(self._state, state)
            self._descriptor.cam1_captured_ns.value = int(observation.cam1.captured_ns)
            self._descriptor.cam2_captured_ns.value = int(observation.cam2.captured_ns)
            self._descriptor.observed_ns.value = int(observation.observed_ns)
            self._descriptor.requested_ns.value = int(request.requested_ns)
            self._descriptor.request_id.value = int(request.request_id)
            self._descriptor.sequence.value += 1
            return True
        finally:
            self._descriptor.lock.release()

    def snapshot_after(self, sequence):
        """Return the newest coherent request newer than *sequence*, if any."""
        with self._descriptor.lock:
            newest = int(self._descriptor.sequence.value)
            if newest <= sequence:
                return None
            cam1 = self._cam1.copy()
            cam2 = self._cam2.copy()
            state = self._state.copy()
            cam1_captured_ns = int(self._descriptor.cam1_captured_ns.value)
            cam2_captured_ns = int(self._descriptor.cam2_captured_ns.value)
            observed_ns = int(self._descriptor.observed_ns.value)
            requested_ns = int(self._descriptor.requested_ns.value)
            request_id = int(self._descriptor.request_id.value)
        return newest, InferenceRequest(
            observation=Observation(
                CameraFrame(cam1, cam1_captured_ns),
                CameraFrame(cam2, cam2_captured_ns),
                state,
                observed_ns,
            ),
            requested_ns=requested_ns,
            request_id=request_id,
        )

    def close(self):
        """Release mappings; only the creating parent unlinks shared blocks."""
        if self._closed:
            return
        self._closed = True
        del self._cam1, self._cam2, self._state
        for block in self._blocks:
            try:
                block.close()
            finally:
                if self._owner:
                    try:
                        block.unlink()
                    except FileNotFoundError:
                        pass


def replace_latest(mailbox, value):
    """Put *value* without waiting; discard a queued older value if possible."""
    try:
        mailbox.put_nowait(value)
        return True
    except stdlib_queue.Full:
        pass
    try:
        while True:
            mailbox.get_nowait()
    except stdlib_queue.Empty:
        pass
    try:
        mailbox.put_nowait(value)
        return True
    except stdlib_queue.Full:
        return False


def take_latest(mailbox):
    """Drain *mailbox* and return only its newest value, if any."""
    latest = None
    try:
        while True:
            latest = mailbox.get_nowait()
    except stdlib_queue.Empty:
        return latest


def create_latest_mailboxes(context=None):
    """Create small latest-only result/status queues for process IPC."""
    context = context or mp.get_context("spawn")
    manager = context.Manager()
    return (
        manager,
        manager.Queue(maxsize=1),
        manager.Queue(maxsize=2),
    )


def _record_inference_images(image_recorder, request):
    if image_recorder is None:
        return False
    return image_recorder.offer(
        request.request_id,
        request.observation.cam1.rgb,
        request.observation.cam2.rgb,
    )


def _worker_main(
    observation_descriptor,
    results,
    status,
    stop_event,
    models_dir,
    fixed_diffusion_noise_seed,
    runtime_package_path,
    image_drain_state,
    runtime_provider,
    trt_engine_cache_dir,
    trt_fp16,
):
    observations = None
    image_recorder = None
    failure = None
    try:
        observations = SharedObservationMailbox.attach(observation_descriptor)
        if runtime_package_path is not None:
            from .runtime_package import InferenceImageRecorder

            image_recorder = InferenceImageRecorder(Path(runtime_package_path))
            image_recorder.start()
        from .runtime import SmolVLARuntime

        runtime = SmolVLARuntime(
            models_dir,
            provider=runtime_provider,
            engines_dir=trt_engine_cache_dir,
            trt_fp16=trt_fp16,
            verbose=False,
        )
        required_provider = {
            "cuda": "CUDAExecutionProvider",
            "trt": "TensorrtExecutionProvider",
        }[runtime_provider]
        runtime.require_provider(required_provider)
        if not runtime.self_test():
            raise RuntimeError("ONNX reference self-test failed")
        noise_source = FixedDiffusionNoise(
            fixed_diffusion_noise_seed, runtime.CHUNK, runtime.MAX_ACTION_DIM
        )
        rtc_support = runtime.rtc_support()
        control_dt_ns = int(round(
            1_000_000_000 / float(runtime.cfg.get("fps", 50))
        ))
        status.put(("ready", {"rtc": rtc_support}))
        consumed_sequence = 0
        previous_normalized = None
        previous_observed_ns = None
        latency_estimate_ns = 0
        while not stop_event.is_set():
            snapshot = observations.snapshot_after(consumed_sequence)
            if snapshot is None:
                stop_event.wait(0.002)
                continue
            consumed_sequence, request = snapshot
            started_ns = time.monotonic_ns()
            inference_delay = 0
            previous_leftover = previous_normalized
            if previous_observed_ns is not None:
                consumed = max(0, int(round(
                    (request.observation.observed_ns - previous_observed_ns)
                    / control_dt_ns
                )))
                if previous_normalized is not None:
                    previous_leftover = previous_normalized[min(consumed, len(previous_normalized)):]
                inference_delay = max(0, int(np.ceil(
                    latency_estimate_ns / control_dt_ns
                )))
            if rtc_support.get("model_rtc"):
                normalized, chunk = runtime.compute_action_chunk_full(
                    request.observation.cam1.rgb,
                    request.observation.cam2.rgb,
                    request.observation.state,
                    noise=noise_source.for_inference(),
                    prev_chunk_left_over=previous_leftover,
                    inference_delay=inference_delay,
                )
            else:
                chunk = runtime.compute_action_chunk(
                    request.observation.cam1.rgb,
                    request.observation.cam2.rgb,
                    request.observation.state,
                    noise=noise_source.for_inference(),
                )
                normalized = None
            previous_normalized = normalized
            previous_observed_ns = request.observation.observed_ns
            latency_estimate_ns = max(0, time.monotonic_ns() - started_ns)
            image_enqueued = _record_inference_images(image_recorder, request)
            replace_latest(
                results,
                InferenceResult(
                    chunk=chunk,
                    observed_ns=request.observation.observed_ns,
                    started_ns=started_ns,
                    finished_ns=time.monotonic_ns(),
                    requested_ns=request.requested_ns,
                    cam1_captured_ns=request.observation.cam1.captured_ns,
                    cam2_captured_ns=request.observation.cam2.captured_ns,
                    input_state=request.observation.state.copy(),
                    fixed_diffusion_noise_seed=fixed_diffusion_noise_seed,
                    request_id=request.request_id,
                    image_enqueued=image_enqueued,
                    normalized_chunk=normalized,
                    rtc_used=bool(rtc_support.get("model_rtc")),
                    inference_delay_steps=inference_delay,
                ),
            )
    except BaseException:
        failure = traceback.format_exc()
        status.put(("error", failure))
    finally:
        image_drain_complete = None
        try:
            if image_recorder is not None:
                image_shutdown = image_recorder.close()
                image_drain_complete = bool(image_shutdown.complete)
        except BaseException:
            image_drain_complete = False
            if failure is None:
                status.put(("error", traceback.format_exc()))
        finally:
            if image_drain_complete is not None and image_drain_state is not None:
                image_drain_state.value = 1 if image_drain_complete else 0
            if observations is not None:
                observations.close()


class InferenceWorkerHandle:
    """Parent-only lifecycle and mailbox interface for one CUDA child."""

    def __init__(
        self,
        context,
        manager,
        process,
        observations,
        results,
        status,
        stop_event,
        image_drain_state=None,
    ):
        self._context = context
        self._manager = manager
        self._process = process
        self._observations = observations
        self._results = results
        self._status = status
        self._stop_event = stop_event
        self._image_drain_state = image_drain_state
        self._ready = False
        self.rtc_support = {}

    def submit(self, request):
        if not isinstance(request, InferenceRequest):
            raise ValueError("request must be an InferenceRequest")
        return self._observations.publish(request)

    def take_result(self):
        self._check_status()
        return take_latest(self._results)

    def raise_if_failed(self, timeout_s):
        """Return ready status, or raise when the child has actually failed."""
        if self._ready:
            return True
        try:
            kind, payload = self._status.get(timeout=timeout_s)
        except stdlib_queue.Empty:
            if not self._process.is_alive():
                raise RuntimeError("inference worker exited without startup status")
            return False
        if kind == "error":
            raise RuntimeError(f"inference worker startup failed:\n{payload}")
        if kind != "ready":
            raise RuntimeError(f"inference worker returned unknown status {kind!r}")
        if isinstance(payload, dict):
            self.rtc_support = dict(payload.get("rtc", {}))
        self._ready = True
        return True

    def _check_status(self):
        try:
            kind, payload = self._status.get_nowait()
        except stdlib_queue.Empty:
            if not self._process.is_alive() and not self._stop_event.is_set():
                raise RuntimeError("inference worker exited unexpectedly")
            return
        if kind == "error":
            raise RuntimeError(f"inference worker failed:\n{payload}")
        if kind == "ready":
            if isinstance(payload, dict):
                self.rtc_support = dict(payload.get("rtc", {}))
            self._ready = True
            return
        raise RuntimeError(f"inference worker returned unknown status {kind!r}")

    def close(self):
        self._stop_event.set()
        self._process.join(timeout=_WORKER_SHUTDOWN_TIMEOUT_S)
        timed_out = self._process.is_alive()
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=_WORKER_TERMINATE_TIMEOUT_S)
        image_drain_complete = None
        if self._image_drain_state is not None:
            state = int(self._image_drain_state.value)
            if state >= 0:
                image_drain_complete = state == 1
        self._observations.close()
        self._manager.shutdown()
        return InferenceWorkerShutdownStatus(
            timed_out=timed_out,
            image_drain_complete=image_drain_complete,
        )


def start_inference_worker(
    models_dir: Path,
    fixed_diffusion_noise_seed: int | None = None,
    runtime_package_path: Path | None = None,
    runtime_environment: Mapping[str, str] | None = None,
    runtime_provider: str = "cuda",
    trt_engine_cache_dir: Path | None = None,
    trt_fp16: bool = False,
):
    """Launch a latest-only CUDA worker without sharing controller objects."""
    runtime_provider = str(runtime_provider).lower()
    if runtime_provider == "tensorrt":
        runtime_provider = "trt"
    if runtime_provider not in {"cuda", "trt"}:
        raise ValueError("runtime_provider must be 'cuda' or 'trt'")
    context = mp.get_context("spawn")
    manager, results, status = create_latest_mailboxes(context)
    observations = SharedObservationMailbox.create(context)
    stop_event = context.Event()
    image_drain_state = (
        None
        if runtime_package_path is None
        else context.Value("i", 0)
    )
    process = context.Process(
        target=_worker_main,
        args=(
            observations.descriptor,
            results,
            status,
            stop_event,
            str(Path(models_dir)),
            fixed_diffusion_noise_seed,
            None if runtime_package_path is None else str(Path(runtime_package_path)),
            image_drain_state,
            runtime_provider,
            None if trt_engine_cache_dir is None else str(Path(trt_engine_cache_dir)),
            bool(trt_fp16),
        ),
        daemon=True,
        name="smolvla-inference",
    )
    # The dynamic linker reads LD_LIBRARY_PATH while the spawned interpreter
    # starts.  Setting it inside _worker_main is too late for ORT's CUDA
    # provider, so pass it through the process environment at launch time.
    try:
        with _CHILD_LAUNCH_LOCK:
            child_base = dict(os.environ)
            if runtime_environment:
                child_base.update({str(k): str(v) for k, v in runtime_environment.items()})
            with temporary_environment(cuda_child_environment(child_base)):
                process.start()
    except BaseException:
        observations.close()
        manager.shutdown()
        raise
    return InferenceWorkerHandle(
        context,
        manager,
        process,
        observations,
        results,
        status,
        stop_event,
        image_drain_state,
    )
