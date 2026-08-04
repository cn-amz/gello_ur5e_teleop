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
    def __init__(self):
        self.steps = []
        self.holds = []
        self.disengaged = False
        self.closed = False
        self.gripper_writes = 0

    def connect(self):
        return True

    def get_current_joints(self):
        return np.zeros(6, dtype=np.float64)

    def engage(self, q):
        self.engaged_q = np.asarray(q).copy()

    def start_loop(self):
        self.loop_started = True

    def step(self, joints, gripper_ctrl):
        self.steps.append(("would_send", np.asarray(joints).copy(), gripper_ctrl))
        return True, "ok"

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


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(prefix="smolvla-controller-") as root:
        path = Path(root)
        test_dry_run_records_would_send_without_gripper_write(path)
        test_sensor_expiry_disengages_without_dispatch(path)
        test_hold_preserves_last_commanded_gripper(path)
    print("PASS autonomous controller")
