"""Offline state-machine contracts for autonomous dispatch."""

import json
from pathlib import Path
import sys
import threading

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from smolvla_edge_deploy.edge.autonomy_types import (
    CameraFrame,
    InferenceResult,
    Observation,
    SensorNotReady,
)
import smolvla_edge_deploy.edge.controller as controller_module
from smolvla_edge_deploy.edge.controller import AutonomyController, RunMode
from smolvla_edge_deploy.edge.autonomy import RobotStateReader
from smolvla_edge_deploy.edge.runtime_package import (
    InferenceImageRecorder,
    RuntimePackageRecorder,
)
from teleop.real.backends import BackendStepResult, RealBackend


class FakeClock:
    def __init__(self, step_ns=20_000_000):
        self.value = 0
        self.step_ns = step_ns

    def __call__(self):
        value = self.value
        self.value += self.step_ns
        return value


class ManualClock:
    def __init__(self):
        self.value = 0

    def __call__(self):
        return self.value

    def advance(self, elapsed_ns):
        self.value += int(elapsed_ns)


class FakeBackend:
    def __init__(self, step_ok=True, step_message="ok", gripper_applied=True,
                 step_result=None):
        self.steps = []
        self.holds = []
        self.connect_calls = 0
        self.disengaged = False
        self.closed = False
        self.gripper_writes = 0
        self.step_ok = step_ok
        self.step_message = step_message
        self.gripper_applied = gripper_applied
        self.step_result = step_result

    def connect(self):
        self.connect_calls += 1
        return True

    def get_current_joints(self):
        return np.zeros(6, dtype=np.float64)

    def engage(self, q):
        self.engaged_q = np.asarray(q).copy()

    def start_loop(self):
        self.loop_started = True

    def step(self, joints, gripper_ctrl):
        self.steps.append(("would_send", np.asarray(joints).copy(), gripper_ctrl))
        if self.step_result is not None:
            return self.step_result
        return BackendStepResult(
            self.step_ok, self.step_message, self.gripper_applied
        )

    def hold(self, q, gripper_ctrl):
        ctrl = None if gripper_ctrl is None else float(gripper_ctrl)
        self.holds.append((np.asarray(q).copy(), ctrl))

    def disengage(self):
        self.disengaged = True

    def close(self):
        self.closed = True


class ReadyFrames:
    def snapshot(self, state, now_ns):
        frame = CameraFrame(np.zeros((1, 1, 3), np.uint8), now_ns)
        return Observation(frame, frame, np.asarray(state, np.float32), now_ns)


class ExpiredFrames:
    def snapshot(self, state, now_ns):
        raise SensorNotReady("camera age exceeds limit")


class FailsAfterArmingFrames:
    """Supply one valid pair, then simulate a live-camera dropout."""

    def __init__(self):
        self.attempts = 0
        self._ready = ReadyFrames()

    def snapshot(self, state, now_ns):
        self.attempts += 1
        if self.attempts == 1:
            return self._ready.snapshot(state, now_ns)
        raise SensorNotReady("camera age exceeds limit")


class RecoveringFrames:
    """Model frames paused by RTDE setup, then fresh again on the next tick."""

    def __init__(self):
        self.attempts = 0
        self._ready = ReadyFrames()

    def snapshot(self, state, now_ns):
        self.attempts += 1
        if self.attempts == 1:
            raise SensorNotReady("camera age 1290000000 ns exceeds limit")
        return self._ready.snapshot(state, now_ns)


class FakeWorker:
    def __init__(self, result=None):
        self.result = result
        self.requests = []
        self.closed = False

    def raise_if_failed(self, timeout_s):
        return True

    def submit(self, request):
        self.requests.append(request)
        return True

    def take_result(self):
        result, self.result = self.result, None
        return result

    def close(self):
        self.closed = True


class SequenceWorker(FakeWorker):
    def __init__(self, results, release_on_take_calls):
        super().__init__()
        self.results = list(results)
        self.release_on_take_calls = set(release_on_take_calls)
        self.take_calls = 0

    def take_result(self):
        self.take_calls += 1
        if self.take_calls in self.release_on_take_calls:
            return self.results.pop(0)
        return None


class PendingThenReadyWorker(FakeWorker):
    """Model the CUDA child remaining alive while ONNX sessions initialize."""

    def __init__(self, result=None, pending_checks=1):
        super().__init__(result)
        self.pending_checks = pending_checks
        self.startup_checks = 0

    def raise_if_failed(self, timeout_s):
        self.startup_checks += 1
        return self.startup_checks > self.pending_checks


class InterruptedStartupWorker(FakeWorker):
    """Model a CUDA child receiving terminal SIGINT during startup."""

    def __init__(self):
        super().__init__()
        self.interrupted = False

    def raise_if_failed(self, timeout_s):
        self.interrupted = True
        raise RuntimeError("inference worker startup failed: KeyboardInterrupt")


class ReadyAtInterruptWorker(FakeWorker):
    """Model Ctrl+C arriving in the same instant the child becomes ready."""

    def __init__(self):
        super().__init__()
        self.interrupted = False

    def raise_if_failed(self, timeout_s):
        self.interrupted = True
        return True


class MemoryAudit:
    def __init__(self):
        self.events = []

    def write(self, event):
        self.events.append(dict(event))


class ThrowingRuntimePackage:
    def __init__(self, *, fail_inference=False, fail_event=False,
                 fail_close=False, order=None):
        self.fail_inference = fail_inference
        self.fail_event = fail_event
        self.fail_close = fail_close
        self.order = order
        self.inference_calls = []
        self.events = []
        self.close_reasons = []

    def record_inference(self, result, *, dispatch_ns, image_enqueued):
        self.inference_calls.append((result, dispatch_ns, image_enqueued))
        if self.fail_inference:
            raise RuntimeError("record inference failed")

    def record_event(self, event):
        self.events.append(dict(event))
        if self.order is not None and event.get("state") == "stopped":
            self.order.append("stopped_event")
        if self.fail_event:
            raise RuntimeError("record event failed")

    def close(self, reason):
        self.close_reasons.append(reason)
        if self.order is not None:
            self.order.append("package_close")
        if self.fail_close:
            raise RuntimeError("package close failed")


def valid_result():
    return InferenceResult(
        chunk=np.zeros((50, 7), dtype=np.float32),
        observed_ns=0,
        started_ns=1,
        finished_ns=1,
    )


def result_with_chunk(chunk, *, observed_ns=0, finished_ns=1):
    return InferenceResult(
        chunk=np.asarray(chunk, dtype=np.float32),
        observed_ns=observed_ns,
        started_ns=1,
        finished_ns=finished_ns,
    )


def read_events(directory):
    path = next(directory.glob("*/events.jsonl"))
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_dry_run_records_would_send_without_gripper_write(tmp_path):
    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(valid_result()),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=FakeClock(),
        sleep=lambda _: None,
    )
    assert controller.run(max_ticks=1) == "tick_limit"
    assert len(backend.steps) == 1
    assert backend.gripper_writes == 0
    dispatch = next(event for event in read_events(tmp_path) if event["event"] == "dispatch")
    assert dispatch["would_send"] is True
    assert dispatch["joint_target"] == [0.0] * 6


def test_controller_mirrors_prediction_and_dispatch_to_runtime_package(tmp_path):
    package = RuntimePackageRecorder(
        tmp_path / "packages", manifest={"schema_version": 1}
    )
    package.start()
    result = InferenceResult(
        chunk=np.ones((50, 7), np.float32),
        observed_ns=0,
        started_ns=1,
        finished_ns=1,
        requested_ns=0,
        cam1_captured_ns=0,
        cam2_captured_ns=0,
        input_state=np.arange(7, dtype=np.float32),
        request_id=9,
        image_enqueued=True,
    )
    controller = AutonomyController(
        backend=FakeBackend(),
        frames=ReadyFrames(),
        worker=FakeWorker(result),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path / "audit",
        runtime_package=package,
        monotonic_ns=FakeClock(),
        sleep=lambda _seconds: None,
    )

    assert controller.run(max_ticks=1) == "tick_limit"

    inference = np.load(package.path / "inference.npz")
    control = np.load(package.path / "control.npz")
    assert inference["request_id"].tolist() == [9]
    assert inference["image_enqueued"].tolist() == [True]
    assert np.array_equal(inference["raw_action_chunk"][0], result.chunk)
    assert control["event_type"].tolist() == ["dispatch"]


def test_controller_assigns_distinct_request_ids_to_inference_rows_and_images(
    tmp_path,
):
    package = RuntimePackageRecorder(
        tmp_path / "packages", manifest={"schema_version": 1}
    )
    package_path = package.start()
    images = InferenceImageRecorder(package_path, max_pairs=2)
    images.start()

    class RecordingEchoWorker(FakeWorker):
        def __init__(self):
            super().__init__()

        def submit(self, request):
            self.requests.append(request)
            marker = int(request.request_id) * 20
            image_enqueued = images.offer(
                request.request_id,
                np.full((4, 4, 3), marker, dtype=np.uint8),
                np.full((4, 4, 3), marker + 1, dtype=np.uint8),
            )
            self.result = InferenceResult(
                chunk=np.zeros((50, 7), dtype=np.float32),
                observed_ns=request.observation.observed_ns,
                started_ns=request.requested_ns,
                finished_ns=request.requested_ns,
                requested_ns=request.requested_ns,
                cam1_captured_ns=request.observation.cam1.captured_ns,
                cam2_captured_ns=request.observation.cam2.captured_ns,
                input_state=request.observation.state.copy(),
                request_id=request.request_id,
                image_enqueued=image_enqueued,
            )
            return True

        def close(self):
            super().close()
            images.close()

    worker = RecordingEchoWorker()
    controller = AutonomyController(
        backend=FakeBackend(),
        frames=ReadyFrames(),
        worker=worker,
        state_reader=lambda: np.arange(7, dtype=np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path / "audit",
        runtime_package=package,
        monotonic_ns=ManualClock(),
        sleep=lambda _seconds: None,
    )

    assert controller.run(max_ticks=2) == "tick_limit"

    request_ids = [request.request_id for request in worker.requests]
    assert request_ids == [1, 2]
    with np.load(package_path / "inference.npz") as inference:
        assert inference["request_id"].tolist() == [1, 2]
        assert inference["cam1_image_path"].tolist() == [
            "frames/cam1/1.jpg",
            "frames/cam1/2.jpg",
        ]
        assert inference["cam2_image_path"].tolist() == [
            "frames/cam2/1.jpg",
            "frames/cam2/2.jpg",
        ]
    inference_events = [
        event for event in read_events(tmp_path / "audit")
        if event["event"] == "inference_result"
    ]
    assert [event["request_id"] for event in inference_events] == [1, 2]
    for camera in ("cam1", "cam2"):
        assert sorted(path.name for path in (package_path / "frames" / camera).glob("*.jpg")) == [
            "1.jpg",
            "2.jpg",
        ]


def test_controller_records_each_diagnostic_servo_hold_without_gripper(tmp_path):
    package = RuntimePackageRecorder(
        tmp_path / "packages", manifest={"schema_version": 1}
    )
    package.start()
    result = InferenceResult(
        chunk=np.ones((50, 7), np.float32),
        observed_ns=0,
        started_ns=1,
        finished_ns=1,
        requested_ns=0,
        cam1_captured_ns=0,
        cam2_captured_ns=0,
        input_state=np.arange(7, dtype=np.float32),
        request_id=10,
        image_enqueued=True,
    )
    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(result),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path / "audit",
        runtime_package=package,
        diagnostic_servo_hold=True,
        monotonic_ns=ManualClock(),
        sleep=lambda _seconds: None,
    )

    assert controller.run(max_ticks=3) == "tick_limit"

    inference = np.load(package.path / "inference.npz")
    control = np.load(package.path / "control.npz")
    assert inference["request_id"].tolist() == [10]
    assert control["event_type"].tolist() == ["servo_hold_dispatch"] * 3
    assert np.isnan(control["gripper_ctrl"]).all()
    assert np.isnan(control["raw_action"][:, 6]).all()
    assert all(step[2] is None for step in backend.steps)


def test_controller_records_watchdog_hold_to_runtime_package(tmp_path):
    package = RuntimePackageRecorder(
        tmp_path / "packages", manifest={"schema_version": 1}
    )
    package.start()
    backend = FakeBackend()
    measured_state = np.arange(7, dtype=np.float32) + 0.5
    measured_dq = np.arange(6, dtype=np.float64) + 10.0
    backend.get_current_joint_velocities = lambda: measured_dq.copy()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(),
        state_reader=lambda: measured_state.copy(),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path / "audit",
        runtime_package=package,
        monotonic_ns=ManualClock(),
        sleep=lambda _seconds: None,
    )

    assert controller.run(max_ticks=1) == "tick_limit"

    control = np.load(package.path / "control.npz")
    assert control["event_type"].tolist() == ["hold"]
    assert np.isnan(control["gripper_ctrl"]).all()
    assert np.array_equal(control["measured_q"][0], measured_state[:6])
    assert np.array_equal(control["measured_dq"][0], measured_dq)
    assert np.isnan(control["raw_action"]).all()
    assert np.isnan(control["joint_target"]).all()
    assert np.isnan(control["blended_joint_target"]).all()
    assert np.isnan(control["filtered_joint_target"]).all()
    assert backend.steps == []
    assert len(backend.holds) == 1


def test_controller_records_stale_prediction_before_latency_stop(tmp_path):
    package = RuntimePackageRecorder(
        tmp_path / "packages", manifest={"schema_version": 1}
    )
    package.start()
    result = InferenceResult(
        chunk=np.ones((50, 7), np.float32),
        observed_ns=0,
        started_ns=1,
        finished_ns=1,
        request_id=91,
        image_enqueued=False,
    )
    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(result),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path / "audit",
        runtime_package=package,
        monotonic_ns=FakeClock(),
        sleep=lambda _seconds: None,
        max_sensor_to_result_ns=1,
    )

    assert controller.run(max_ticks=1) == "inference_timeout"

    inference = np.load(package.path / "inference.npz")
    control = np.load(package.path / "control.npz")
    assert inference["request_id"].tolist() == [91]
    assert inference["image_enqueued"].tolist() == [False]
    assert control["event_type"].tolist() == []
    assert backend.steps == []


def test_controller_audits_result_ignored_by_scheduler_publication(tmp_path):
    first = InferenceResult(
        chunk=np.ones((50, 7), np.float32),
        observed_ns=0,
        started_ns=1,
        finished_ns=2,
        request_id=31,
    )
    duplicate = InferenceResult(
        chunk=np.ones((50, 7), np.float32),
        observed_ns=0,
        started_ns=3,
        finished_ns=4,
        request_id=32,
    )
    audit_root = tmp_path / "audit"
    controller = AutonomyController(
        backend=FakeBackend(),
        frames=ReadyFrames(),
        worker=SequenceWorker([first, duplicate], release_on_take_calls={1, 2}),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=audit_root,
        monotonic_ns=ManualClock(),
        sleep=lambda _seconds: None,
    )

    assert controller.run(max_ticks=2) == "tick_limit"

    results = [
        event for event in read_events(audit_root)
        if event["event"] == "inference_result"
    ]
    assert [event["request_id"] for event in results] == [31, 32]
    assert "block_id" in results[0]
    assert "block_id" not in results[1]


def test_controller_closes_worker_then_package_before_backend(tmp_path):
    order = []

    class OrderedWorker(FakeWorker):
        def close(self):
            super().close()
            order.append("worker_close")

    worker = OrderedWorker()

    class OrderedPackage(RuntimePackageRecorder):
        def record_event(self, event):
            super().record_event(event)
            if event.get("state") == "stopped":
                order.append("stopped_event")

        def close(self, reason):
            assert worker.closed is True
            order.append("package_close")
            super().close(reason)

    class OrderedBackend(FakeBackend):
        def close(self):
            super().close()
            order.append("backend_close")

    package = OrderedPackage(
        tmp_path / "packages", manifest={"schema_version": 1}
    )
    package.start()
    controller = AutonomyController(
        backend=OrderedBackend(),
        frames=ReadyFrames(),
        worker=worker,
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path / "audit",
        runtime_package=package,
        monotonic_ns=ManualClock(),
        sleep=lambda _seconds: None,
    )

    assert controller.run(max_ticks=1) == "tick_limit"
    assert order == [
        "worker_close", "stopped_event", "package_close", "backend_close"
    ]


def test_stalled_runtime_writer_timeout_allows_controller_cleanup(tmp_path):
    order = []
    audit_events = []
    release = threading.Event()
    writer_entered = threading.Event()

    class OrderedAudit:
        def __init__(self, _root):
            pass

        def start(self):
            return None

        def write(self, event):
            audit_events.append(dict(event))
            if event.get("state") == "stopped":
                order.append("stopped_event")

        def close(self):
            order.append("audit_close")

    class OrderedBackend(FakeBackend):
        def disengage(self):
            super().disengage()
            order.append("disengage")

        def close(self):
            super().close()
            order.append("backend_close")

    class ImageDrainIncomplete:
        image_drain_complete = False

    class OrderedWorker(FakeWorker):
        def close(self):
            super().close()
            order.append("worker_close")
            return ImageDrainIncomplete()

    class OrderedRecorder(RuntimePackageRecorder):
        def close(self, reason):
            order.append("package_close_start")
            status = super().close(reason)
            order.append("package_close_return")
            return status

    recorder = OrderedRecorder(
        tmp_path / "packages",
        manifest={"schema_version": 1},
        shutdown_timeout_s=0.05,
    )
    package_path = recorder.start()
    original_write_npz = recorder._write_npz

    def stalled_write_npz(filename, arrays):
        writer_entered.set()
        release.wait(timeout=2.0)
        original_write_npz(filename, arrays)

    recorder._write_npz = stalled_write_npz
    backend = OrderedBackend()
    worker = OrderedWorker()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=worker,
        state_reader=lambda: np.zeros(7, dtype=np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path / "audit",
        runtime_package=recorder,
        monotonic_ns=ManualClock(),
        sleep=lambda _seconds: None,
    )
    outcome = {}
    finished = threading.Event()

    def run_controller():
        outcome["reason"] = controller.run(max_ticks=1)
        finished.set()

    original_audit_writer = controller_module.JsonlAuditWriter
    controller_module.JsonlAuditWriter = OrderedAudit
    run_thread = threading.Thread(target=run_controller, daemon=True)
    try:
        run_thread.start()
        assert writer_entered.wait(timeout=1.0)
        completed_before_release = finished.wait(timeout=0.5)
        assert completed_before_release is True
        assert recorder.shutdown_status.timed_out is True
        assert recorder.shutdown_status.incomplete is True
        shutdown_event = next(
            event for event in audit_events
            if event.get("event") == "runtime_package_shutdown"
        )
        assert shutdown_event["timed_out"] is True
        assert shutdown_event["incomplete"] is True
    finally:
        release.set()
        run_thread.join(timeout=1.0)
        if recorder._thread is not None:
            recorder._thread.join(timeout=1.0)
        controller_module.JsonlAuditWriter = original_audit_writer

    assert outcome["reason"] == "tick_limit"
    assert backend.disengaged is True
    assert backend.closed is True
    assert recorder.shutdown_status.timed_out is True
    assert recorder.shutdown_status.incomplete is True
    assert order == [
        "disengage",
        "worker_close",
        "stopped_event",
        "package_close_start",
        "package_close_return",
        "backend_close",
        "audit_close",
    ]
    summary = json.loads((package_path / "summary.json").read_text())
    assert summary["worker_image_drain_status"] == "incomplete"


def test_worker_close_failure_cannot_skip_remaining_cleanup(tmp_path):
    order = []

    class OrderedAudit:
        def __init__(self, _root):
            pass

        def start(self):
            return None

        def write(self, event):
            if event.get("state") == "stopped":
                order.append("stopped_event")

        def close(self):
            order.append("audit_close")

    class OrderedBackend(FakeBackend):
        def disengage(self):
            super().disengage()
            order.append("disengage")

        def close(self):
            super().close()
            order.append("backend_close")

    class ThrowingWorker(FakeWorker):
        def close(self):
            self.closed = True
            order.append("worker_close")
            raise RuntimeError("worker cleanup failed")

    package = RuntimePackageRecorder(
        tmp_path / "packages", manifest={"schema_version": 1}
    )
    package_path = package.start()
    backend = OrderedBackend()
    worker = ThrowingWorker()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=worker,
        state_reader=lambda: np.zeros(7, dtype=np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path / "audit",
        runtime_package=package,
        monotonic_ns=ManualClock(),
        sleep=lambda _seconds: None,
    )
    original_audit_writer = controller_module.JsonlAuditWriter
    controller_module.JsonlAuditWriter = OrderedAudit
    try:
        reason = controller.run(max_ticks=1)
    finally:
        controller_module.JsonlAuditWriter = original_audit_writer

    assert reason == "tick_limit"
    assert backend.disengaged is True
    assert backend.closed is True
    assert order == [
        "disengage",
        "worker_close",
        "stopped_event",
        "backend_close",
        "audit_close",
    ]
    summary = json.loads((package_path / "summary.json").read_text())
    assert summary["worker_image_drain_status"] == "incomplete"


def test_default_controller_closes_backend_before_failing_final_audit(tmp_path):
    order = []

    class FailingFinalAudit:
        def __init__(self, _root):
            pass

        def start(self):
            return None

        def write(self, event):
            if event.get("state") == "stopped":
                order.append("stopped_audit")
                raise RuntimeError("final audit failed")

        def close(self):
            order.append("audit_close")

    class OrderedWorker(FakeWorker):
        def close(self):
            super().close()
            order.append("worker_close")

    class OrderedBackend(FakeBackend):
        def close(self):
            super().close()
            order.append("backend_close")

    original_audit_writer = controller_module.JsonlAuditWriter
    controller_module.JsonlAuditWriter = FailingFinalAudit
    try:
        controller = AutonomyController(
            backend=OrderedBackend(),
            frames=ReadyFrames(),
            worker=OrderedWorker(),
            state_reader=lambda: np.zeros(7, np.float32),
            mode=RunMode.DRY_RUN,
            audit_root=tmp_path,
            monotonic_ns=ManualClock(),
            sleep=lambda _seconds: None,
        )
        raised = None
        try:
            controller.run(max_ticks=1)
        except RuntimeError as exc:
            raised = str(exc)
    finally:
        controller_module.JsonlAuditWriter = original_audit_writer

    assert raised == "final audit failed"
    assert order == [
        "worker_close", "backend_close", "stopped_audit", "audit_close"
    ], order


def test_record_inference_failure_preserves_stale_stop_reason_and_cleanup(tmp_path):
    recorder = ThrowingRuntimePackage(fail_inference=True)
    backend = FakeBackend()
    worker = FakeWorker(InferenceResult(
        chunk=np.ones((50, 7), np.float32),
        observed_ns=0,
        started_ns=1,
        finished_ns=1,
        request_id=92,
    ))
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=worker,
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        runtime_package=recorder,
        monotonic_ns=FakeClock(),
        sleep=lambda _seconds: None,
        max_sensor_to_result_ns=1,
    )

    assert controller.run(max_ticks=1) == "inference_timeout"
    assert len(recorder.inference_calls) == 1
    assert recorder.close_reasons == ["inference_timeout"]
    assert worker.closed is True
    assert backend.closed is True


def test_record_event_failure_is_ignored_after_primary_audit_write(tmp_path):
    recorder = ThrowingRuntimePackage(fail_event=True)
    backend = FakeBackend()
    worker = FakeWorker()
    audit_root = tmp_path / "audit"
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=worker,
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=audit_root,
        runtime_package=recorder,
        monotonic_ns=ManualClock(),
        sleep=lambda _seconds: None,
    )

    assert controller.run(max_ticks=1) == "tick_limit"

    events = read_events(audit_root)
    assert events[-1]["state"] == "stopped"
    assert recorder.events[-1]["state"] == "stopped"
    assert recorder.close_reasons == ["tick_limit"]
    assert worker.closed is True
    assert backend.closed is True


def test_package_close_failure_cannot_skip_backend_or_audit_cleanup(tmp_path):
    order = []

    class OrderedAudit:
        def __init__(self, _root):
            pass

        def start(self):
            return None

        def write(self, event):
            if event.get("state") == "stopped":
                order.append("stopped_audit")

        def close(self):
            order.append("audit_close")

    class OrderedWorker(FakeWorker):
        def close(self):
            super().close()
            order.append("worker_close")

    class OrderedBackend(FakeBackend):
        def close(self):
            super().close()
            order.append("backend_close")

    recorder = ThrowingRuntimePackage(fail_close=True, order=order)
    original_audit_writer = controller_module.JsonlAuditWriter
    controller_module.JsonlAuditWriter = OrderedAudit
    try:
        backend = OrderedBackend()
        worker = OrderedWorker()
        controller = AutonomyController(
            backend=backend,
            frames=ReadyFrames(),
            worker=worker,
            state_reader=lambda: np.zeros(7, np.float32),
            mode=RunMode.DRY_RUN,
            audit_root=tmp_path,
            runtime_package=recorder,
            monotonic_ns=ManualClock(),
            sleep=lambda _seconds: None,
        )
        reason = controller.run(max_ticks=1)
    finally:
        controller_module.JsonlAuditWriter = original_audit_writer

    assert reason == "tick_limit"
    assert recorder.close_reasons == ["tick_limit"]
    assert order == [
        "worker_close", "stopped_audit", "stopped_event", "package_close",
        "backend_close", "audit_close",
    ], order
    assert worker.closed is True
    assert backend.closed is True


def test_package_controller_cleans_up_after_failing_final_audit(tmp_path):
    order = []

    class FailingFinalAudit:
        def __init__(self, _root):
            pass

        def start(self):
            return None

        def write(self, event):
            if event.get("state") == "stopped":
                order.append("stopped_audit")
                raise RuntimeError("final audit failed")

        def close(self):
            order.append("audit_close")

    class OrderedWorker(FakeWorker):
        def close(self):
            super().close()
            order.append("worker_close")

    class OrderedBackend(FakeBackend):
        def close(self):
            super().close()
            order.append("backend_close")

    recorder = ThrowingRuntimePackage(order=order)
    original_audit_writer = controller_module.JsonlAuditWriter
    controller_module.JsonlAuditWriter = FailingFinalAudit
    try:
        backend = OrderedBackend()
        worker = OrderedWorker()
        controller = AutonomyController(
            backend=backend,
            frames=ReadyFrames(),
            worker=worker,
            state_reader=lambda: np.zeros(7, np.float32),
            mode=RunMode.DRY_RUN,
            audit_root=tmp_path,
            runtime_package=recorder,
            monotonic_ns=ManualClock(),
            sleep=lambda _seconds: None,
        )
        raised = None
        try:
            controller.run(max_ticks=1)
        except RuntimeError as exc:
            raised = str(exc)
    finally:
        controller_module.JsonlAuditWriter = original_audit_writer

    assert raised == "final audit failed"
    assert recorder.close_reasons == ["tick_limit"]
    assert order == [
        "worker_close", "stopped_audit", "package_close", "backend_close",
        "audit_close",
    ], order
    assert worker.closed is True
    assert backend.closed is True


def test_diagnostic_servo_hold_uses_step_with_one_seeded_target_and_no_gripper(tmp_path):
    """The diagnostic must exercise servoJ through the safety backend only."""
    backend = FakeBackend()
    safe_target = np.array([0.31, -0.42, 0.53, -0.64, 0.75, -0.86])
    backend.last_safe_joint_target = safe_target
    measured_state = np.array([0.11, -0.12, 0.13, -0.14, 0.15, -0.16, 0.7])
    clock = ManualClock()
    audit_root = tmp_path / "diagnostic_servo_hold"
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(valid_result()),
        state_reader=lambda: measured_state,
        mode=RunMode.EXECUTING,
        audit_root=audit_root,
        diagnostic_servo_hold=True,
        monotonic_ns=clock,
        sleep=lambda seconds: clock.advance(seconds * 1e9),
    )
    assert controller.run(max_ticks=3) == "tick_limit"
    assert len(backend.steps) == 3
    assert all(
        np.array_equal(step[1], safe_target) and step[2] is None
        for step in backend.steps
    )
    assert backend.holds == []
    events = read_events(audit_root)
    assert [event["event"] for event in events].count("servo_hold_dispatch") == 3
    dispatches = [
        event for event in events if event["event"] == "servo_hold_dispatch"
    ]
    assert all(
        event["gripper_ctrl"] is None
        and event["gripper_applied"] is False
        and event["gripper_permission"] is None
        and event["gripper_applied_ctrl"] is None
        for event in dispatches
    )
    assert not any(event["event"] == "dispatch" for event in events)


def test_diagnostic_servo_hold_times_out_when_inference_stalls(tmp_path):
    """A diagnostic may not mask a stalled inference worker."""
    clock = ManualClock()
    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path / "diagnostic_timeout",
        diagnostic_servo_hold=True,
        monotonic_ns=clock,
        sleep=lambda seconds: clock.advance(seconds * 1e9),
        max_sensor_to_result_ns=40_000_000,
    )
    assert controller.run() == "inference_timeout"
    assert len(backend.steps) == 3
    assert backend.holds == []


def test_pending_inference_timeout_starts_when_the_observation_is_ready(tmp_path):
    """Synchronous simulation rendering must not consume worker time budget."""
    clock = ManualClock()

    class RenderedFrames:
        def snapshot(self, state, _now_ns):
            # Model two renders finishing 100 ms after controller tick start.
            clock.advance(100_000_000)
            captured_ns = clock()
            frame = CameraFrame(np.zeros((1, 1, 3), np.uint8), captured_ns)
            return Observation(frame, frame, np.asarray(state, np.float32), captured_ns)

    controller = AutonomyController(
        backend=FakeBackend(),
        frames=RenderedFrames(),
        worker=FakeWorker(),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.SIMULATION,
        audit_root=tmp_path / "rendered_observation",
        monotonic_ns=clock,
        sleep=lambda _seconds: None,
        max_sensor_to_result_ns=40_000_000,
    )
    assert controller.run(max_ticks=1) == "tick_limit"


def test_inference_audit_records_result_provenance_and_legacy_noise_mode(tmp_path):
    """Audit provenance must describe the actual worker input, not a policy guess."""
    clock = ManualClock()
    clock.value = 1_000
    provenance_result = InferenceResult(
        chunk=np.zeros((50, 7), dtype=np.float32),
        observed_ns=900,
        started_ns=950,
        finished_ns=990,
        requested_ns=800,
        cam1_captured_ns=700,
        cam2_captured_ns=750,
        input_state=np.arange(7, dtype=np.float32),
        fixed_diffusion_noise_seed=17,
        request_id=23,
        image_enqueued=True,
    )
    provenance_root = tmp_path / "provenance"
    provenance_controller = AutonomyController(
        backend=FakeBackend(),
        frames=ReadyFrames(),
        worker=FakeWorker(provenance_result),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=provenance_root,
        monotonic_ns=clock,
        sleep=lambda _seconds: None,
    )
    assert provenance_controller.run(max_ticks=1) == "tick_limit"
    event = next(
        event
        for event in read_events(provenance_root)
        if event["event"] == "inference_result"
    )
    assert event["requested_ns"] == 800
    assert event["cam1_captured_ns"] == 700
    assert event["cam2_captured_ns"] == 750
    assert event["input_state"] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert event["fixed_diffusion_noise_seed"] == 17
    assert event["request_id"] == 23
    assert event["image_enqueued"] is True
    assert event["noise_mode"] == "fixed_per_worker"
    assert event["cam1_age_ns"] == 300
    assert event["cam2_age_ns"] == 250
    assert event["camera_skew_ns"] == 50

    legacy_root = tmp_path / "legacy"
    legacy_controller = AutonomyController(
        backend=FakeBackend(),
        frames=ReadyFrames(),
        worker=FakeWorker(valid_result()),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=legacy_root,
        monotonic_ns=ManualClock(),
        sleep=lambda _seconds: None,
    )
    assert legacy_controller.run(max_ticks=1) == "tick_limit"
    legacy_event = next(
        event
        for event in read_events(legacy_root)
        if event["event"] == "inference_result"
    )
    assert legacy_event["noise_mode"] == "fresh_per_inference"


def test_controller_waits_for_worker_ready_before_connecting(tmp_path):
    """A live CUDA child still loading ONNX must block RTDE connection."""
    worker = PendingThenReadyWorker(valid_result())

    class StartupGatedBackend(FakeBackend):
        def connect(self):
            self.startup_checks_at_connect = worker.startup_checks
            return super().connect()

    backend = StartupGatedBackend()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=worker,
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=FakeClock(),
        sleep=lambda _: None,
    )
    assert controller.run(max_ticks=1) == "tick_limit"
    assert worker.startup_checks == 2
    assert backend.startup_checks_at_connect == 2


def test_operator_stop_beats_worker_startup_interrupt(tmp_path):
    """Ctrl+C during CUDA startup is an operator stop, not a worker fault."""
    backend = FakeBackend()
    worker = InterruptedStartupWorker()
    audit_root = tmp_path / "operator_stop_startup"
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=worker,
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=audit_root,
        stop_requested=lambda: worker.interrupted,
    )
    assert controller.run() == "operator_stop"
    assert backend.connect_calls == 0
    assert worker.closed is True
    events = read_events(audit_root)
    assert any(
        event["event"] == "stop" and event["reason"] == "operator_stop"
        for event in events
    )


def test_operator_stop_before_ready_never_connects_rtde(tmp_path):
    """A ready/status race cannot open RTDE after Ctrl+C was requested."""
    backend = FakeBackend()
    worker = ReadyAtInterruptWorker()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=worker,
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path / "operator_stop_ready_race",
        stop_requested=lambda: worker.interrupted,
    )
    assert controller.run() == "operator_stop"
    assert backend.connect_calls == 0
    assert worker.closed is True


def test_sensor_expiry_disengages_without_dispatch(tmp_path):
    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend,
        frames=FailsAfterArmingFrames(),
        worker=FakeWorker(),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=FakeClock(),
        sleep=lambda _: None,
    )
    assert controller.run(max_ticks=2) == "sensor_not_ready"
    assert backend.steps == []
    assert backend.disengaged is True


def test_waits_for_a_fresh_camera_pair_before_arming(tmp_path):
    """A transient post-RTDE stale pair must not abort a safe startup."""
    backend = FakeBackend()
    frames = RecoveringFrames()
    controller = AutonomyController(
        backend=backend,
        frames=frames,
        worker=FakeWorker(valid_result()),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=FakeClock(),
        sleep=lambda _seconds: None,
    )
    assert controller.run(max_ticks=1) == "tick_limit"
    assert frames.attempts == 2
    assert hasattr(backend, "engaged_q")
    assert len(backend.steps) == 1


def test_startup_sensor_wait_times_out_without_arming(tmp_path):
    """A permanently stale stream must fail closed before control is armed."""
    clock = ManualClock()
    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend,
        frames=ExpiredFrames(),
        worker=FakeWorker(),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=clock,
        sleep=lambda seconds: clock.advance(seconds * 1e9),
        startup_sensor_timeout_ns=40_000_000,
    )
    assert controller.run() == "sensor_startup_timeout"
    assert not hasattr(backend, "engaged_q")
    assert backend.steps == []


def test_execute_startup_timeout_never_starts_control_or_moves(tmp_path):
    """The execute path must stay inert until its first fresh camera pair."""
    clock = ManualClock()
    backend = FakeBackend()
    audit_root = tmp_path / "execute_startup_timeout"
    controller = AutonomyController(
        backend=backend,
        frames=ExpiredFrames(),
        worker=FakeWorker(),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.EXECUTING,
        audit_root=audit_root,
        monotonic_ns=clock,
        sleep=lambda seconds: clock.advance(seconds * 1e9),
        startup_sensor_timeout_ns=40_000_000,
    )
    assert controller.run() == "sensor_startup_timeout"
    assert not hasattr(backend, "engaged_q")
    assert not hasattr(backend, "loop_started")
    assert backend.steps == []
    assert backend.holds == []
    assert backend.disengaged is True
    assert backend.closed is True
    events = read_events(audit_root)
    assert any(event["event"] == "sensor_wait" for event in events)
    assert any(
        event["event"] == "stop" and event["reason"] == "sensor_startup_timeout"
        for event in events
    )


def test_hold_is_watchdog_only_and_never_reissues_gripper(tmp_path):
    """Only an accepted policy action may change the physical gripper."""
    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.EXECUTING,
        audit_root=tmp_path,
    )
    controller._dispatch(MemoryAudit(), np.array([0, 0, 0, 0, 0, 0, 1], np.float32))
    controller._hold(MemoryAudit(), np.zeros(7, np.float32))
    assert backend.holds[-1][1] is None


def test_floor_veto_audits_close_only_gripper_dispatches(tmp_path):
    """A floor veto may close once, but must never reopen the gripper."""
    start = np.array([-1.57, -1.57, -1.57, -1.57, 1.57, 0.0])

    class FakeRobot:
        def get_joint_positions(self):
            return start.copy()

        def servo_joints(self, _target):
            return True

        def keep_alive(self):
            return True

        def is_healthy(self):
            return True, "ok"

    class FakeGripper:
        def __init__(self):
            self.commands = []
            self.acknowledged_ctrl = None

        def set_from_ctrl_255(self, ctrl):
            if not self.commands or self.commands[-1] != ctrl:
                self.commands.append(ctrl)
            return self.acknowledged_ctrl == ctrl

    backend = RealBackend(
        dry_run=True, use_gripper=False, fk_check=lambda _q: 0.01
    )
    backend.robot = FakeRobot()
    backend.gripper = FakeGripper()
    backend.engage(start)
    reader = RobotStateReader(backend)
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(),
        state_reader=reader,
        mode=RunMode.EXECUTING,
        audit_root=tmp_path,
    )
    audit = MemoryAudit()
    controller._dispatch(audit, np.concatenate((start, [1.0])).astype(np.float32))
    assert backend.gripper.commands == [255.0]
    assert reader()[-1] == 0.0
    assert audit.events[-1]["gripper_permission"] == "close_only"
    assert audit.events[-1]["gripper_applied"] is False

    backend.gripper.acknowledged_ctrl = 255.0
    controller._dispatch(audit, np.concatenate((start, [1.0])).astype(np.float32))
    assert reader()[-1] == 1.0
    assert audit.events[-1]["gripper_permission"] == "close_only"
    assert audit.events[-1]["gripper_applied"] is True

    controller._dispatch(audit, np.concatenate((start, [0.0])).astype(np.float32))
    assert backend.gripper.commands == [255.0]
    assert reader()[-1] == 1.0
    assert audit.events[-1]["gripper_permission"] == "close_only"
    assert audit.events[-1]["gripper_applied"] is False


def test_generic_safety_hold_audits_blocked_gripper_permission(tmp_path):
    """An invalid safety hold must keep policy gripper feedback unchanged."""
    start = np.array([-1.57, -1.57, -1.57, -1.57, 1.57, 0.0])

    class FakeRobot:
        def get_joint_positions(self):
            return start.copy()

        def servo_joints(self, _target):
            return True

        def keep_alive(self):
            return True

        def is_healthy(self):
            return True, "ok"

    backend = RealBackend(dry_run=True, use_gripper=False, fk_check=lambda _q: 1.0)
    backend.robot = FakeRobot()
    backend.engage(start)
    reader = RobotStateReader(backend)
    reader.set_gripper_closedness(1.0)
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(),
        state_reader=reader,
        mode=RunMode.EXECUTING,
        audit_root=tmp_path,
    )
    audit = MemoryAudit()
    controller._dispatch(
        audit, np.concatenate((np.full(6, np.nan), [0.0])).astype(np.float32)
    )
    assert audit.events[-1]["gripper_permission"] == "blocked"
    assert audit.events[-1]["gripper_applied"] is False
    assert reader()[-1] == 1.0


def test_dispatch_audits_confirmed_deadband_gripper_control(tmp_path):
    """Policy feedback uses the acknowledged target, not the raw action."""
    start = np.array([-1.57, -1.57, -1.57, -1.57, 1.57, 0.0])

    class FakeRobot:
        def get_joint_positions(self):
            return start.copy()

        def servo_joints(self, _target):
            return True

        def keep_alive(self):
            return True

        def is_healthy(self):
            return True, "ok"

    class FakeGripper:
        def __init__(self):
            self.commands = []
            self.acknowledged_ctrl = None

        def set_from_ctrl_255(self, ctrl):
            if not self.commands or self.commands[-1] != ctrl:
                self.commands.append(ctrl)
            return self.acknowledged_ctrl == ctrl

    backend = RealBackend(
        dry_run=True, use_gripper=False, fk_check=lambda _q: 0.35
    )
    backend.robot = FakeRobot()
    backend.gripper = FakeGripper()
    backend.engage(start)
    reader = RobotStateReader(backend)
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(),
        state_reader=reader,
        mode=RunMode.EXECUTING,
        audit_root=tmp_path,
    )
    audit = MemoryAudit()
    controller._dispatch(audit, np.concatenate((start, [1.0])))
    backend.gripper.acknowledged_ctrl = 255.0
    controller._dispatch(audit, np.concatenate((start, [254.5 / 255.0])))

    event = audit.events[-1]
    assert event["gripper_ctrl"] == 254.5
    assert event["gripper_applied_ctrl"] == 255.0
    assert reader()[-1] == 1.0


def test_dispatch_ignores_nonfinite_backend_gripper_confirmation(tmp_path):
    """Malformed backend confirmation must not poison policy state."""
    class NonfiniteConfirmationBackend(FakeBackend):
        def step(self, joints, gripper_ctrl):
            self.steps.append(("would_send", np.asarray(joints).copy(), gripper_ctrl))
            return BackendStepResult(
                True, "ok", True, "normal", float("nan")
            )

    class RecordingReader:
        def __init__(self):
            self.closedness = 0.0
            self.updates = []

        def set_gripper_closedness(self, value):
            self.updates.append(value)
            self.closedness = value

    reader = RecordingReader()
    controller = AutonomyController(
        backend=NonfiniteConfirmationBackend(),
        frames=ReadyFrames(),
        worker=FakeWorker(),
        state_reader=reader,
        mode=RunMode.EXECUTING,
        audit_root=tmp_path,
    )
    audit = MemoryAudit()
    controller._dispatch(audit, np.array([0, 0, 0, 0, 0, 0, 1], np.float64))

    assert reader.updates == []
    assert reader.closedness == 0.0
    assert audit.events[-1]["gripper_applied"] is False
    assert audit.events[-1]["gripper_applied_ctrl"] is None


def test_dispatch_leaves_legacy_gripper_outcome_unconfirmed(tmp_path):
    """A field-less legacy success cannot advance policy gripper state."""
    class LegacyBackend(FakeBackend):
        def step(self, joints, gripper_ctrl):
            self.steps.append(("would_send", np.asarray(joints).copy(), gripper_ctrl))
            return True, "ok"

    class RecordingReader:
        def __init__(self):
            self.closedness = 0.0
            self.updates = []

        def set_gripper_closedness(self, value):
            self.updates.append(value)
            self.closedness = value

    reader = RecordingReader()
    controller = AutonomyController(
        backend=LegacyBackend(),
        frames=ReadyFrames(),
        worker=FakeWorker(),
        state_reader=reader,
        mode=RunMode.EXECUTING,
        audit_root=tmp_path,
    )
    audit = MemoryAudit()
    controller._dispatch(audit, np.array([0, 0, 0, 0, 0, 0, 1], np.float64))

    assert reader.updates == []
    assert reader.closedness == 0.0
    assert audit.events[-1]["gripper_applied"] is False
    assert audit.events[-1]["gripper_applied_ctrl"] is None


def test_stale_inference_result_stops_before_dispatch(tmp_path):
    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(valid_result()),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=FakeClock(),
        sleep=lambda _: None,
        max_sensor_to_result_ns=1,
    )
    assert controller.run(max_ticks=1) == "inference_timeout"
    assert backend.steps == []
    assert backend.disengaged is True


def test_controller_dispatches_scheduler_blend_and_audits_trajectory_metadata(tmp_path):
    clock = ManualClock()
    backend = FakeBackend(step_result=BackendStepResult(
        True,
        "ok",
        filtered_joint_target=np.arange(6, dtype=np.float64),
        filter_clamped=("velocity",),
        filter_reason="rate limited",
    ))
    backend.get_current_joint_velocities = lambda: np.arange(6, dtype=np.float64)
    audit_root = tmp_path / "blended_dispatch"
    worker = SequenceWorker([
        result_with_chunk(np.zeros((50, 7), np.float32), observed_ns=0, finished_ns=0),
        result_with_chunk(np.pad(np.full((50, 6), 10.0, np.float32), ((0, 0), (0, 1))),
                          observed_ns=80_000_000, finished_ns=80_000_000),
    ], release_on_take_calls={1, 5})
    controller = AutonomyController(
        backend=backend, frames=ReadyFrames(), worker=worker,
        state_reader=lambda: np.zeros(7, np.float32), mode=RunMode.DRY_RUN,
        audit_root=audit_root, monotonic_ns=clock,
        sleep=lambda seconds: clock.advance(seconds * 1e9),
    )
    assert controller.run(max_ticks=7) == "tick_limit"
    sent = [entry[1][0] for entry in backend.steps]
    assert sent[4] == 0.0
    assert 0.0 < sent[5] < 10.0
    dispatches = [e for e in read_events(audit_root) if e["event"] == "dispatch"]
    assert {"action_time_ns", "block_id", "blend_weight", "outgoing_joint_target",
            "incoming_joint_target", "blended_joint_target", "measured_q"} <= dispatches[-1].keys()
    assert dispatches[-1]["filtered_joint_target"] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert dispatches[-1]["filter_clamped"] == ["velocity"]
    assert dispatches[-1]["filter_reason"] == "rate limited"
    assert dispatches[-1]["measured_q"] == [0.0] * 6
    assert dispatches[-1]["measured_dq"] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_dispatch_omits_malformed_optional_joint_velocity_telemetry(tmp_path):
    backend = FakeBackend()
    backend.get_current_joint_velocities = lambda: np.full(6, np.nan)
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
    )
    audit = MemoryAudit()
    controller._dispatch(
        audit,
        np.array([0, 0, 0, 0, 0, 0, 0], np.float32),
        measured_q=np.zeros(6),
    )
    assert audit.events[-1]["measured_dq"] is None


def test_invalid_chunk_and_backend_rejection_fail_closed(tmp_path):
    invalid_backend = FakeBackend()
    invalid = AutonomyController(
        backend=invalid_backend,
        frames=ReadyFrames(),
        worker=FakeWorker(result_with_chunk(np.full((50, 7), np.nan))),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=FakeClock(),
        sleep=lambda _: None,
    )
    assert invalid.run(max_ticks=1).startswith("invalid_action_chunk:")
    assert invalid_backend.steps == []
    rejected_backend = FakeBackend(step_ok=False, step_message="filter veto")
    rejected = AutonomyController(
        backend=rejected_backend,
        frames=ReadyFrames(),
        worker=FakeWorker(valid_result()),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=FakeClock(),
        sleep=lambda _: None,
    )
    assert rejected.run(max_ticks=1) == "backend_rejected: filter veto"
    assert rejected_backend.disengaged is True


def test_manual_stop_and_runtime_limit_are_audited(tmp_path):
    manual_backend = FakeBackend()
    manual = AutonomyController(
        backend=manual_backend,
        frames=ReadyFrames(),
        worker=FakeWorker(),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=FakeClock(),
        sleep=lambda _: None,
        stop_requested=lambda: True,
    )
    assert manual.run() == "operator_stop"
    assert manual_backend.connect_calls == 0
    assert manual_backend.disengaged is False
    assert manual_backend.closed is True
    timeout = AutonomyController(
        backend=FakeBackend(),
        frames=ReadyFrames(),
        worker=FakeWorker(valid_result()),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=FakeClock(),
        sleep=lambda _: None,
        max_runtime_ns=1,
    )
    assert timeout.run() == "runtime_timeout"


def test_overrun_resyncs_without_a_servoj_burst(tmp_path):
    """A late scheduler tick must not catch up by emitting adjacent actions."""
    clock = ManualClock()

    class TimedBackend(FakeBackend):
        def __init__(self):
            super().__init__()
            self.step_times_ns = []

        def step(self, joints, gripper_ctrl):
            self.step_times_ns.append(clock.value)
            return super().step(joints, gripper_ctrl)

    sleep_calls = []

    def oversleep(seconds):
        sleep_calls.append(seconds)
        # The first sleep wakes 100ms late; later sleeps honor their request.
        clock.advance(100_000_000 if len(sleep_calls) == 1 else seconds * 1e9)

    backend = TimedBackend()
    chunk = np.zeros((50, 7), np.float32)
    chunk[:, 0] = np.arange(50, dtype=np.float32)
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(result_with_chunk(chunk)),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=clock,
        sleep=oversleep,
    )
    assert controller.run(max_ticks=3) == "tick_limit"
    assert len(backend.step_times_ns) == 3
    gaps = np.diff(backend.step_times_ns)
    assert np.all(gaps >= 20_000_000), gaps
    assert np.allclose(
        [step[1][0] for step in backend.steps], [0.0, 2.5, 3.888]
    )


def test_stall_past_the_entire_chunk_fails_closed(tmp_path):
    clock = ManualClock()

    def oversleep(_seconds):
        clock.advance(1_000_000_000)

    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=FakeWorker(valid_result()),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=clock,
        sleep=oversleep,
    )
    assert controller.run(max_ticks=3).startswith("stale_action_chunk:")
    assert len(backend.steps) == 1


def test_dispatch_time_skips_rows_after_worker_stalls_mid_tick(tmp_path):
    """The action index is measured at servo dispatch, not tick entry."""
    clock = ManualClock()
    audit_root = tmp_path / "dispatch_time_stall"

    class DelayedWorker(FakeWorker):
        def take_result(self):
            clock.advance(100_000_000)
            return super().take_result()

    chunk = np.zeros((50, 7), np.float32)
    chunk[:, 0] = np.arange(50, dtype=np.float32)
    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=DelayedWorker(result_with_chunk(chunk)),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=audit_root,
        monotonic_ns=clock,
        sleep=lambda _seconds: None,
    )
    assert controller.run(max_ticks=1) == "tick_limit"
    dispatch = next(
        event for event in read_events(audit_root) if event["event"] == "dispatch"
    )
    assert backend.steps[0][1][0] == 0.0
    assert dispatch["action_time_ns"] == 100_000_000
    assert dispatch["incoming_joint_target"][0] == 5.0


def test_dispatch_time_rejects_chunk_expired_by_worker_stall(tmp_path):
    clock = ManualClock()

    class DelayedWorker(FakeWorker):
        def take_result(self):
            clock.advance(1_000_000_000)
            return super().take_result()

    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=DelayedWorker(valid_result()),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=clock,
        sleep=lambda _seconds: None,
        max_sensor_to_result_ns=2_000_000_000,
    )
    assert controller.run(max_ticks=1).startswith("stale_action_chunk:")
    assert backend.steps == []


def test_busy_observation_mailbox_still_times_out_inference(tmp_path):
    clock = ManualClock()

    class BusyWorker(FakeWorker):
        def submit(self, request):
            self.requests.append(request)
            return False

    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=BusyWorker(),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=clock,
        sleep=lambda seconds: clock.advance(seconds * 1e9),
        max_sensor_to_result_ns=300_000_000,
    )
    assert controller.run() == "inference_timeout"
    assert backend.steps == []
    assert len(backend.holds) >= 15


def test_audit_start_failure_closes_worker_without_connecting(tmp_path):
    blocked_root = tmp_path / "not-a-directory"
    blocked_root.write_text("block audit directory creation")
    backend = FakeBackend()
    worker = FakeWorker()
    controller = AutonomyController(
        backend=backend,
        frames=ReadyFrames(),
        worker=worker,
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=blocked_root,
    )
    assert controller.run() == "controller_error: NotADirectoryError"
    assert backend.connect_calls == 0
    assert backend.closed is True
    assert worker.closed is True


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(prefix="smolvla-controller-") as root:
        path = Path(root)
        test_dry_run_records_would_send_without_gripper_write(path)
        test_controller_mirrors_prediction_and_dispatch_to_runtime_package(
            path / "runtime_dispatch"
        )
        test_controller_assigns_distinct_request_ids_to_inference_rows_and_images(
            path / "runtime_request_ids"
        )
        test_controller_records_each_diagnostic_servo_hold_without_gripper(
            path / "runtime_servo_hold"
        )
        test_controller_records_watchdog_hold_to_runtime_package(
            path / "runtime_hold"
        )
        test_controller_records_stale_prediction_before_latency_stop(
            path / "runtime_stale"
        )
        test_controller_audits_result_ignored_by_scheduler_publication(
            path / "ignored_publication"
        )
        test_controller_closes_worker_then_package_before_backend(
            path / "runtime_close_order"
        )
        test_stalled_runtime_writer_timeout_allows_controller_cleanup(
            path / "runtime_stalled_close"
        )
        test_worker_close_failure_cannot_skip_remaining_cleanup(
            path / "worker_close_failure"
        )
        test_default_controller_closes_backend_before_failing_final_audit(
            path / "default_close_order"
        )
        test_record_inference_failure_preserves_stale_stop_reason_and_cleanup(
            path / "throwing_inference_recorder"
        )
        test_record_event_failure_is_ignored_after_primary_audit_write(
            path / "throwing_event_recorder"
        )
        test_package_close_failure_cannot_skip_backend_or_audit_cleanup(
            path / "throwing_close_recorder"
        )
        test_package_controller_cleans_up_after_failing_final_audit(
            path / "package_final_audit_failure"
        )
        test_diagnostic_servo_hold_uses_step_with_one_seeded_target_and_no_gripper(path)
        test_diagnostic_servo_hold_times_out_when_inference_stalls(path)
        test_inference_audit_records_result_provenance_and_legacy_noise_mode(path)
        test_controller_waits_for_worker_ready_before_connecting(path)
        test_operator_stop_beats_worker_startup_interrupt(path)
        test_operator_stop_before_ready_never_connects_rtde(path)
        test_sensor_expiry_disengages_without_dispatch(path)
        test_waits_for_a_fresh_camera_pair_before_arming(path)
        test_startup_sensor_wait_times_out_without_arming(path)
        test_execute_startup_timeout_never_starts_control_or_moves(path)
        test_hold_is_watchdog_only_and_never_reissues_gripper(path)
        test_floor_veto_audits_close_only_gripper_dispatches(path)
        test_dispatch_audits_confirmed_deadband_gripper_control(path)
        test_dispatch_ignores_nonfinite_backend_gripper_confirmation(path)
        test_dispatch_leaves_legacy_gripper_outcome_unconfirmed(path)
        test_generic_safety_hold_audits_blocked_gripper_permission(path)
        test_stale_inference_result_stops_before_dispatch(path)
        test_controller_dispatches_scheduler_blend_and_audits_trajectory_metadata(path)
        test_dispatch_omits_malformed_optional_joint_velocity_telemetry(path)
        test_invalid_chunk_and_backend_rejection_fail_closed(path)
        test_manual_stop_and_runtime_limit_are_audited(path)
        test_overrun_resyncs_without_a_servoj_burst(path)
        test_stall_past_the_entire_chunk_fails_closed(path)
        test_dispatch_time_skips_rows_after_worker_stalls_mid_tick(path)
        test_dispatch_time_rejects_chunk_expired_by_worker_stall(path)
        test_busy_observation_mailbox_still_times_out_inference(path)
        test_audit_start_failure_closes_worker_without_connecting(path)
    print("PASS autonomous controller")
