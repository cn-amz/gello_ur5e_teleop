"""Spawned CUDA inference worker with latest-only IPC mailboxes."""

import multiprocessing as mp
import os
from pathlib import Path
import queue as stdlib_queue
import threading
import time
import traceback

from .autonomy_types import InferenceRequest, InferenceResult
from .environment import cuda_child_environment, temporary_environment


_CHILD_LAUNCH_LOCK = threading.Lock()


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
    """Create synchronous capacity-one queues for latest-only process IPC."""
    context = context or mp.get_context("spawn")
    manager = context.Manager()
    return (
        manager,
        manager.Queue(maxsize=1),
        manager.Queue(maxsize=1),
        manager.Queue(maxsize=2),
    )


def _worker_main(requests, results, status, stop_event, models_dir):
    try:
        from .runtime import SmolVLARuntime

        runtime = SmolVLARuntime(models_dir, provider="cuda", verbose=False)
        runtime.require_provider("CUDAExecutionProvider")
        if not runtime.self_test():
            raise RuntimeError("ONNX reference self-test failed")
        status.put(("ready", None))
        while not stop_event.is_set():
            request = take_latest(requests)
            if request is None:
                stop_event.wait(0.002)
                continue
            if not isinstance(request, InferenceRequest):
                raise RuntimeError("inference worker received an invalid request")
            started_ns = time.monotonic_ns()
            chunk = runtime.compute_action_chunk(
                request.observation.cam1.rgb,
                request.observation.cam2.rgb,
                request.observation.state,
            )
            replace_latest(
                results,
                InferenceResult(
                    chunk=chunk,
                    observed_ns=request.observation.observed_ns,
                    started_ns=started_ns,
                    finished_ns=time.monotonic_ns(),
                ),
            )
    except BaseException:
        status.put(("error", traceback.format_exc()))


class InferenceWorkerHandle:
    """Parent-only lifecycle and mailbox interface for one CUDA child."""

    def __init__(self, context, manager, process, requests, results, status, stop_event):
        self._context = context
        self._manager = manager
        self._process = process
        self._requests = requests
        self._results = results
        self._status = status
        self._stop_event = stop_event
        self._ready = False

    def submit(self, request):
        if not isinstance(request, InferenceRequest):
            raise ValueError("request must be an InferenceRequest")
        return replace_latest(self._requests, request)

    def take_result(self):
        self._check_status()
        return take_latest(self._results)

    def raise_if_failed(self, timeout_s):
        if self._ready:
            return
        try:
            kind, payload = self._status.get(timeout=timeout_s)
        except stdlib_queue.Empty as exc:
            if not self._process.is_alive():
                raise RuntimeError("inference worker exited without startup status") from exc
            raise RuntimeError("inference worker did not become ready in time") from exc
        if kind == "error":
            raise RuntimeError(f"inference worker startup failed:\n{payload}")
        if kind != "ready":
            raise RuntimeError(f"inference worker returned unknown status {kind!r}")
        self._ready = True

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
            self._ready = True
            return
        raise RuntimeError(f"inference worker returned unknown status {kind!r}")

    def close(self):
        self._stop_event.set()
        self._process.join(timeout=2.0)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=1.0)
        self._manager.shutdown()


def start_inference_worker(models_dir: Path):
    """Launch a latest-only CUDA worker without sharing controller objects."""
    context = mp.get_context("spawn")
    manager, requests, results, status = create_latest_mailboxes(context)
    stop_event = context.Event()
    process = context.Process(
        target=_worker_main,
        args=(
            requests,
            results,
            status,
            stop_event,
            str(Path(models_dir)),
        ),
        daemon=True,
        name="smolvla-inference",
    )
    # The dynamic linker reads LD_LIBRARY_PATH while the spawned interpreter
    # starts.  Setting it inside _worker_main is too late for ORT's CUDA
    # provider, so pass it through the process environment at launch time.
    with _CHILD_LAUNCH_LOCK:
        with temporary_environment(cuda_child_environment(os.environ)):
            process.start()
    return InferenceWorkerHandle(
        context, manager, process, requests, results, status, stop_event
    )
