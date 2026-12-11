"""Offline contracts for the spawned inference worker."""

from pathlib import Path
import os
import sys
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from smolvla_edge_deploy.edge.inference_worker import (
    FixedDiffusionNoise,
    InferenceWorkerHandle,
    SharedObservationMailbox,
    create_latest_mailboxes,
    replace_latest,
    start_inference_worker,
    take_latest,
)
from smolvla_edge_deploy.edge import inference_worker as worker_module
from smolvla_edge_deploy.edge.autonomy_types import (
    CameraFrame,
    InferenceRequest,
    InferenceResult,
    Observation,
)


def _snapshot_in_spawned_child(descriptor, start_event, result_queue):
    """Verify that a separately spawned worker can attach and read one slot."""
    mailbox = SharedObservationMailbox.attach(descriptor)
    try:
        if not start_event.wait(timeout=5):
            raise RuntimeError("parent did not publish an observation")
        sequence, request = mailbox.snapshot_after(0)
        result_queue.put((
            sequence,
            int(request.observation.cam1.rgb[0, 0, 0]),
            int(request.observation.cam2.rgb[0, 0, 0]),
            request.observation.state.tolist(),
            request.observation.observed_ns,
        ))
    finally:
        mailbox.close()


def test_replace_latest_discards_stale_request():
    manager, queue, _status = create_latest_mailboxes()
    try:
        replace_latest(queue, "old")
        replace_latest(queue, "new")
        assert take_latest(queue) == "new"
    finally:
        manager.shutdown()


def test_fixed_diffusion_noise_reuses_one_float32_sample_per_worker():
    source = FixedDiffusionNoise(seed=7, chunk=50, max_action_dim=32)
    first = source.for_inference()
    second = source.for_inference()
    assert first is second
    assert first.shape == (1, 50, 32)
    assert first.dtype == np.float32
    assert np.array_equal(first, FixedDiffusionNoise(7, 50, 32).for_inference())


def test_fresh_diffusion_noise_source_preserves_runtime_default_sampling():
    assert FixedDiffusionNoise(None, 50, 32).for_inference() is None


def test_inference_result_preserves_request_input_provenance():
    input_state = np.arange(7, dtype=np.float32)
    result = InferenceResult(
        chunk=np.zeros((50, 7), dtype=np.float32),
        observed_ns=103,
        started_ns=105,
        finished_ns=106,
        requested_ns=104,
        cam1_captured_ns=101,
        cam2_captured_ns=102,
        input_state=input_state,
        fixed_diffusion_noise_seed=7,
        request_id=77,
        image_enqueued=True,
    )
    assert result.requested_ns == 104
    assert result.cam1_captured_ns == 101
    assert result.cam2_captured_ns == 102
    assert np.array_equal(result.input_state, np.arange(7, dtype=np.float32))
    assert result.fixed_diffusion_noise_seed == 7
    assert result.request_id == 77
    assert result.image_enqueued is True


def test_worker_records_the_snapshot_images_with_its_request_id():
    class Images:
        def __init__(self):
            self.calls = []

        def offer(self, request_id, cam1, cam2):
            self.calls.append((request_id, cam1.copy(), cam2.copy()))
            return True

    images = Images()
    request = InferenceRequest(
        Observation(
            CameraFrame(np.full((2, 2, 3), 1, np.uint8), 1),
            CameraFrame(np.full((2, 2, 3), 2, np.uint8), 2),
            np.zeros(7, np.float32),
            3,
        ),
        requested_ns=4,
        request_id=55,
    )
    assert worker_module._record_inference_images(images, request) is True
    assert images.calls[0][0] == 55
    assert images.calls[0][1][0, 0, 0] == 1
    assert images.calls[0][2][0, 0, 0] == 2


def test_worker_skips_image_recording_without_a_runtime_package():
    request = InferenceRequest(
        Observation(
            CameraFrame(np.zeros((2, 2, 3), np.uint8), 1),
            CameraFrame(np.zeros((2, 2, 3), np.uint8), 2),
            np.zeros(7, np.float32),
            3,
        ),
        requested_ns=4,
        request_id=55,
    )
    assert worker_module._record_inference_images(None, request) is False


def test_worker_handle_surfaces_child_startup_failure():
    handle = start_inference_worker(Path("missing-model-directory"))
    try:
        try:
            handle.raise_if_failed(timeout_s=5)
        except RuntimeError as exc:
            assert "inference worker" in str(exc)
        else:
            raise AssertionError("missing model directory must fail worker startup")
    finally:
        handle.close()


def test_worker_handle_reports_live_startup_as_pending():
    """A still-alive child with no status yet is not an error condition."""
    class EmptyStatus:
        def get(self, timeout):
            raise worker_module.stdlib_queue.Empty

    class LiveProcess:
        def is_alive(self):
            return True

    handle = InferenceWorkerHandle(
        context=None,
        manager=None,
        process=LiveProcess(),
        observations=None,
        results=None,
        status=EmptyStatus(),
        stop_event=None,
    )
    assert handle.raise_if_failed(timeout_s=0.001) is False


def test_worker_handle_reports_incomplete_image_drain_after_shutdown_timeout():
    class FakeManager:
        def __init__(self):
            self.shutdown_called = False

        def shutdown(self):
            self.shutdown_called = True

    class FakeObservations:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class FakeStopEvent:
        def __init__(self):
            self.set_called = False

        def set(self):
            self.set_called = True

    class StalledProcess:
        def __init__(self):
            self.alive = True
            self.join_timeouts = []
            self.terminate_called = False

        def join(self, timeout):
            self.join_timeouts.append(timeout)

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.terminate_called = True
            self.alive = False

    class ImageDrainState:
        value = 0

    manager = FakeManager()
    observations = FakeObservations()
    stop_event = FakeStopEvent()
    process = StalledProcess()
    handle = InferenceWorkerHandle(
        context=None,
        manager=manager,
        process=process,
        observations=observations,
        results=None,
        status=None,
        stop_event=stop_event,
        image_drain_state=ImageDrainState(),
    )

    status = handle.close()

    assert status.timed_out is True
    assert status.image_drain_complete is False
    assert process.join_timeouts == [2.0, 1.0]
    assert process.terminate_called is True
    assert stop_event.set_called is True
    assert observations.closed is True
    assert manager.shutdown_called is True


def test_worker_launch_inherits_cuda_libraries_before_spawn():
    """LD_LIBRARY_PATH must exist when Python's spawned loader starts."""
    observed = {}

    class FakeManager:
        def Queue(self, maxsize):
            return object()

        def shutdown(self):
            return None

    class FakeLock:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeValue:
        def __init__(self, value):
            self.value = value

    class FakeEvent:
        def set(self):
            return None

        def is_set(self):
            return False

    class FakeProcess:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def start(self):
            observed["ld_library_path_at_start"] = os.environ.get("LD_LIBRARY_PATH")

        def join(self, timeout):
            return None

        def is_alive(self):
            return False

        def terminate(self):
            return None

    class FakeContext:
        def Manager(self):
            return FakeManager()

        def Event(self):
            return FakeEvent()

        def Lock(self):
            return FakeLock()

        def Value(self, _typecode, value):
            return FakeValue(value)

        def Process(self, **kwargs):
            return FakeProcess(**kwargs)

    original_context = worker_module.mp.get_context
    original_environment = worker_module.cuda_child_environment
    original_ld_library_path = os.environ.get("LD_LIBRARY_PATH")
    worker_module.mp.get_context = lambda _method: FakeContext()
    worker_module.cuda_child_environment = lambda _base: {
        "LD_LIBRARY_PATH": "/test/cublas:/test/cudnn"
    }
    handle = None
    try:
        handle = worker_module.start_inference_worker(
            Path("models"),
            runtime_provider="trt",
            trt_engine_cache_dir=Path("/models/fixed_task/onnx/engines/ort_trt_fp16"),
            trt_fp16=True,
        )
    finally:
        worker_module.mp.get_context = original_context
        worker_module.cuda_child_environment = original_environment
    try:
        assert handle._image_drain_state is None
    finally:
        handle.close()
    assert observed["ld_library_path_at_start"] == "/test/cublas:/test/cudnn"
    assert os.environ.get("LD_LIBRARY_PATH") == original_ld_library_path
    assert handle._process.kwargs["args"][-3:] == (
        "trt", "/models/fixed_task/onnx/engines/ort_trt_fp16", True,
    )


def test_shared_observation_mailbox_copies_full_frames_without_a_queue_payload():
    context = worker_module.mp.get_context("spawn")
    mailbox = SharedObservationMailbox.create(context)
    try:
        cam1 = np.full((480, 640, 3), 1, dtype=np.uint8)
        cam2 = np.full((480, 640, 3), 2, dtype=np.uint8)
        request = InferenceRequest(
            observation=Observation(
                CameraFrame(cam1, 101),
                CameraFrame(cam2, 102),
                np.arange(7, dtype=np.float32),
                observed_ns=103,
            ),
            requested_ns=104,
        )
        assert mailbox.publish(request) is True
        sequence, restored = mailbox.snapshot_after(0)
        assert sequence == 1
        assert restored.observation.cam1.rgb[0, 0, 0] == 1
        assert restored.observation.cam2.rgb[0, 0, 0] == 2
        assert restored.observation.observed_ns == 103
        assert mailbox.snapshot_after(sequence) is None
    finally:
        mailbox.close()


def test_shared_observation_mailbox_preserves_request_id_in_snapshot():
    context = worker_module.mp.get_context("spawn")
    mailbox = SharedObservationMailbox.create(context)
    try:
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        request = InferenceRequest(
            observation=Observation(
                CameraFrame(rgb, 101), CameraFrame(rgb, 102),
                np.arange(7, dtype=np.float32), observed_ns=103,
            ),
            requested_ns=104,
            request_id=77,
        )
        assert mailbox.publish(request) is True
        _sequence, restored = mailbox.snapshot_after(0)
        assert restored.request_id == 77
    finally:
        mailbox.close()


def test_shared_observation_mailbox_attaches_in_a_spawned_child():
    context = worker_module.mp.get_context("spawn")
    mailbox = SharedObservationMailbox.create(context)
    start_event = context.Event()
    result_queue = context.Queue()
    process = context.Process(
        target=_snapshot_in_spawned_child,
        args=(mailbox.descriptor, start_event, result_queue),
    )
    try:
        process.start()
        cam1 = np.full((480, 640, 3), 3, dtype=np.uint8)
        cam2 = np.full((480, 640, 3), 4, dtype=np.uint8)
        request = InferenceRequest(
            observation=Observation(
                CameraFrame(cam1, 201),
                CameraFrame(cam2, 202),
                np.arange(7, dtype=np.float32),
                observed_ns=203,
            ),
            requested_ns=204,
        )
        assert mailbox.publish(request) is True
        start_event.set()
        sequence, first, second, state, observed_ns = result_queue.get(timeout=5)
        assert (sequence, first, second, state, observed_ns) == (
            1, 3, 4, list(range(7)), 203
        )
        process.join(timeout=5)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=1)
        result_queue.close()
        result_queue.join_thread()
        mailbox.close()


def test_shared_observation_mailbox_drops_a_busy_publish_without_blocking():
    context = worker_module.mp.get_context("spawn")
    mailbox = SharedObservationMailbox.create(context)
    try:
        zeros = np.zeros((480, 640, 3), dtype=np.uint8)
        request = InferenceRequest(
            observation=Observation(
                CameraFrame(zeros, 1), CameraFrame(zeros, 1),
                np.zeros(7, dtype=np.float32), observed_ns=1,
            ),
            requested_ns=1,
        )
        assert mailbox.descriptor.lock.acquire(False)
        try:
            started = time.monotonic()
            assert mailbox.publish(request) is False
            assert time.monotonic() - started < 0.1
        finally:
            mailbox.descriptor.lock.release()
    finally:
        mailbox.close()


def test_cuda_worker_end_to_end(models_dir):
    """Optional hardware-free integration check using local ONNX weights."""
    handle = start_inference_worker(models_dir)
    try:
        handle.raise_if_failed(timeout_s=30)
        now_ns = time.monotonic_ns()
        zeros = np.zeros((480, 640, 3), dtype=np.uint8)
        handle.submit(InferenceRequest(
            observation=Observation(
                CameraFrame(zeros, now_ns),
                CameraFrame(zeros, now_ns),
                np.zeros(7, dtype=np.float32),
                observed_ns=now_ns,
            ),
            requested_ns=now_ns,
        ))
        deadline = time.monotonic() + 15.0
        result = None
        while time.monotonic() < deadline:
            result = handle.take_result()
            if result is not None:
                break
            time.sleep(0.01)
        assert result is not None, "CUDA worker produced no result within 15 seconds"
        assert result.chunk.shape == (50, 7)
        assert np.all(np.isfinite(result.chunk))
        assert result.image_enqueued is False
    finally:
        handle.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path,
                        help="run the optional local CUDA worker integration test")
    args = parser.parse_args()
    test_replace_latest_discards_stale_request()
    test_fixed_diffusion_noise_reuses_one_float32_sample_per_worker()
    test_fresh_diffusion_noise_source_preserves_runtime_default_sampling()
    test_inference_result_preserves_request_input_provenance()
    test_worker_records_the_snapshot_images_with_its_request_id()
    test_worker_skips_image_recording_without_a_runtime_package()
    test_worker_handle_surfaces_child_startup_failure()
    test_worker_handle_reports_live_startup_as_pending()
    test_worker_handle_reports_incomplete_image_drain_after_shutdown_timeout()
    test_worker_launch_inherits_cuda_libraries_before_spawn()
    test_shared_observation_mailbox_copies_full_frames_without_a_queue_payload()
    test_shared_observation_mailbox_preserves_request_id_in_snapshot()
    test_shared_observation_mailbox_attaches_in_a_spawned_child()
    test_shared_observation_mailbox_drops_a_busy_publish_without_blocking()
    if args.models:
        test_cuda_worker_end_to_end(args.models)
    print("PASS inference worker lifecycle")
