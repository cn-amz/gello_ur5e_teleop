"""Offline state-machine contracts for autonomous dispatch."""

import json
from pathlib import Path
import sys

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
from smolvla_edge_deploy.edge.controller import AutonomyController, RunMode


class FakeClock:
    def __init__(self, step_ns=20_000_000):
        self.value = 0
        self.step_ns = step_ns

    def __call__(self):
        value = self.value
        self.value += self.step_ns
        return value


class FakeBackend:
    def __init__(self, step_ok=True, step_message="ok"):
        self.steps = []
        self.holds = []
        self.connect_calls = 0
        self.disengaged = False
        self.closed = False
        self.gripper_writes = 0
        self.step_ok = step_ok
        self.step_message = step_message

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
        return self.step_ok, self.step_message

    def hold(self, q, gripper_ctrl):
        self.holds.append((np.asarray(q).copy(), float(gripper_ctrl)))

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


class FakeWorker:
    def __init__(self, result=None):
        self.result = result
        self.requests = []
        self.closed = False

    def raise_if_failed(self, timeout_s):
        return None

    def submit(self, request):
        self.requests.append(request)
        return True

    def take_result(self):
        result, self.result = self.result, None
        return result

    def close(self):
        self.closed = True


class MemoryAudit:
    def __init__(self):
        self.events = []

    def write(self, event):
        self.events.append(dict(event))


def valid_result():
    return InferenceResult(
        chunk=np.zeros((50, 7), dtype=np.float32),
        observed_ns=0,
        started_ns=1,
        finished_ns=1,
    )


def result_with_chunk(chunk):
    return InferenceResult(
        chunk=np.asarray(chunk, dtype=np.float32),
        observed_ns=0,
        started_ns=1,
        finished_ns=1,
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


def test_sensor_expiry_disengages_without_dispatch(tmp_path):
    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend,
        frames=ExpiredFrames(),
        worker=FakeWorker(),
        state_reader=lambda: np.zeros(7, np.float32),
        mode=RunMode.DRY_RUN,
        audit_root=tmp_path,
        monotonic_ns=FakeClock(),
        sleep=lambda _: None,
    )
    assert controller.run(max_ticks=1) == "sensor_not_ready"
    assert backend.steps == []
    assert backend.disengaged is True


def test_hold_preserves_last_commanded_gripper(tmp_path):
    """A policy close must not be undone while waiting for the next chunk."""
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
    assert backend.holds[-1][1] == 255.0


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


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(prefix="smolvla-controller-") as root:
        path = Path(root)
        test_dry_run_records_would_send_without_gripper_write(path)
        test_sensor_expiry_disengages_without_dispatch(path)
        test_hold_preserves_last_commanded_gripper(path)
        test_stale_inference_result_stops_before_dispatch(path)
        test_invalid_chunk_and_backend_rejection_fail_closed(path)
        test_manual_stop_and_runtime_limit_are_audited(path)
    print("PASS autonomous controller")
