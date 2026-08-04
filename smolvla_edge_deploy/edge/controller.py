"""Parent-process state machine for safe SmolVLA action dispatch."""

from enum import Enum
import time

import numpy as np

from .audit import JsonlAuditWriter
from .autonomy_types import InferenceRequest, SensorNotReady
from .scheduler import ActionChunkScheduler, InvalidActionChunk, StaleActionChunk


class RunMode(str, Enum):
    DRY_RUN = "dry_run"
    EXECUTING = "executing"


class RunState(str, Enum):
    INIT = "init"
    WAITING = "waiting"
    ARMED = "armed"
    STOPPED = "stopped"


class StopRun(RuntimeError):
    """Intentional fail-closed terminal condition."""


class AutonomyController:
    """Own RTDE lifecycle while inference remains in an isolated child."""

    def __init__(
        self,
        *,
        backend,
        frames,
        worker,
        state_reader,
        mode,
        audit_root,
        monotonic_ns=time.monotonic_ns,
        sleep=time.sleep,
        control_dt_ns=20_000_000,
        max_sensor_to_result_ns=300_000_000,
        max_runtime_ns=60_000_000_000,
        startup_sensor_timeout_ns=2_000_000_000,
        worker_startup_timeout_ns=10_000_000_000,
        worker_startup_poll_ns=50_000_000,
        stop_requested=lambda: False,
    ):
        self.backend = backend
        self.frames = frames
        self.worker = worker
        self.state_reader = state_reader
        self.mode = RunMode(mode)
        self.audit_root = audit_root
        self.monotonic_ns = monotonic_ns
        self.sleep = sleep
        self.control_dt_ns = int(control_dt_ns)
        self.max_sensor_to_result_ns = int(max_sensor_to_result_ns)
        self.max_runtime_ns = int(max_runtime_ns)
        self.startup_sensor_timeout_ns = int(startup_sensor_timeout_ns)
        self.worker_startup_timeout_ns = int(worker_startup_timeout_ns)
        self.worker_startup_poll_ns = int(worker_startup_poll_ns)
        self.stop_requested = stop_requested
        self.scheduler = ActionChunkScheduler(control_dt_ns=self.control_dt_ns)
        self.state = RunState.INIT

    def run(self, max_ticks=None):
        """Run until a safety stop, user stop, timeout, or test tick limit."""
        audit = None
        audit_started = False
        connected = False
        reason = "unknown"
        start_ns = None
        pending_since_ns = None
        startup_sensor_wait_started_ns = None
        tick = 0
        next_deadline_ns = None
        try:
            audit = JsonlAuditWriter(self.audit_root)
            audit.start()
            audit_started = True
            self._write(audit, "state", state=self.state.value)
            worker_startup_deadline_ns = (
                self.monotonic_ns() + self.worker_startup_timeout_ns
            )
            while True:
                if self.stop_requested():
                    raise StopRun("operator_stop")
                remaining_ns = worker_startup_deadline_ns - self.monotonic_ns()
                if remaining_ns <= 0:
                    raise StopRun("inference_startup_timeout")
                if self.worker.raise_if_failed(
                    timeout_s=min(
                        self.worker_startup_poll_ns / 1_000_000_000,
                        remaining_ns / 1_000_000_000,
                    )
                ):
                    break
            if self.stop_requested():
                raise StopRun("operator_stop")
            self.backend.connect()
            connected = True
            self.state = RunState.WAITING
            self._write(audit, "state", state=self.state.value)
            while True:
                now_ns = self.monotonic_ns()
                if self.stop_requested():
                    raise StopRun("operator_stop")
                if start_ns is not None and now_ns - start_ns >= self.max_runtime_ns:
                    raise StopRun("runtime_timeout")
                state = np.asarray(self.state_reader(), dtype=np.float32)
                if state.shape != (7,) or not np.all(np.isfinite(state)):
                    raise StopRun("invalid_state")
                try:
                    observation = self.frames.snapshot(state, now_ns)
                except SensorNotReady as exc:
                    # RTDE receive setup can block Python camera callbacks
                    # briefly.  Before arming, wait only for a *new* valid
                    # pair; no engage/start_loop/step call is permitted here.
                    if self.state is not RunState.WAITING:
                        raise
                    if startup_sensor_wait_started_ns is None:
                        startup_sensor_wait_started_ns = now_ns
                        self._write(audit, "sensor_wait", detail=str(exc))
                    if (now_ns - startup_sensor_wait_started_ns
                            >= self.startup_sensor_timeout_ns):
                        raise StopRun("sensor_startup_timeout")
                    self.sleep(self.control_dt_ns / 1_000_000_000)
                    continue
                if self.state is RunState.WAITING:
                    self.backend.engage(state[:6])
                    if self.mode is RunMode.EXECUTING:
                        self.backend.start_loop()
                    self.state = RunState.ARMED
                    start_ns = now_ns
                    self._write(audit, "state", state=self.state.value)
                request = InferenceRequest(observation=observation, requested_ns=now_ns)
                self.worker.submit(request)
                if pending_since_ns is None:
                    pending_since_ns = now_ns
                result = self.worker.take_result()
                # Work submitted above can stall (or simply be descheduled)
                # after the tick began.  Safety and action timing must use
                # the instant immediately before selecting the servo target.
                dispatch_ns = self.monotonic_ns()
                if result is not None:
                    latency_ns = dispatch_ns - result.observed_ns
                    if latency_ns > self.max_sensor_to_result_ns:
                        raise StopRun("inference_timeout")
                    try:
                        first_index = self.scheduler.publish(result)
                    except (InvalidActionChunk, StaleActionChunk) as exc:
                        raise StopRun(f"invalid_action_chunk: {exc}") from exc
                    if first_index is not None:
                        pending_since_ns = None
                        self._write(
                            audit,
                            "inference_result",
                            observed_ns=result.observed_ns,
                            finished_ns=result.finished_ns,
                            latency_ns=latency_ns,
                            first_action_index=first_index,
                        )
                try:
                    action = self.scheduler.next_action_at(dispatch_ns)
                except StaleActionChunk as exc:
                    raise StopRun(f"stale_action_chunk: {exc}") from exc
                if action is None:
                    if pending_since_ns is not None and dispatch_ns - pending_since_ns > self.max_sensor_to_result_ns:
                        raise StopRun("inference_timeout")
                    self._hold(audit, state)
                else:
                    self._dispatch(audit, action)
                tick += 1
                if max_ticks is not None and tick >= max_ticks:
                    raise StopRun("tick_limit")
                if next_deadline_ns is None:
                    next_deadline_ns = now_ns + self.control_dt_ns
                else:
                    next_deadline_ns += self.control_dt_ns
                finished_ns = self.monotonic_ns()
                delay_ns = next_deadline_ns - finished_ns
                if delay_ns <= 0:
                    # Never catch up by issuing a servo burst.  Discard the
                    # missed schedule and wait a full period from this tick.
                    next_deadline_ns = finished_ns + self.control_dt_ns
                    delay_ns = self.control_dt_ns
                self.sleep(delay_ns / 1_000_000_000)
        except SensorNotReady as exc:
            reason = "sensor_not_ready"
            if audit_started:
                self._write(audit, "stop", reason=reason, detail=str(exc))
        except StopRun as exc:
            reason = str(exc)
            if audit_started:
                self._write(audit, "stop", reason=reason)
        except Exception as exc:
            if self.stop_requested():
                reason = "operator_stop"
            else:
                reason = f"controller_error: {type(exc).__name__}"
            if audit_started:
                self._write(audit, "stop", reason=reason, detail=str(exc))
        finally:
            self.state = RunState.STOPPED
            if connected:
                self.backend.disengage()
            self.worker.close()
            self.backend.close()
            if audit_started:
                self._write(audit, "state", state=self.state.value, reason=reason)
                audit.close()
        return reason

    def _dispatch(self, audit, action):
        joints = np.asarray(action[:6], dtype=np.float64)
        gripper_ctrl = float(np.clip(action[6], 0.0, 1.0) * 255.0)
        outcome = self.backend.step(joints, gripper_ctrl)
        ok, message = outcome
        # Existing third-party test backends may still return a two-tuple.
        # Treat an unknown outcome conservatively: only an explicit normal
        # success is allowed to advance policy gripper state.
        gripper_applied = bool(
            getattr(outcome, "gripper_applied", ok and message == "ok")
        )
        gripper_permission = getattr(
            outcome, "gripper_permission", "normal" if ok else "blocked"
        )
        gripper_applied_ctrl = getattr(outcome, "gripper_applied_ctrl", None)
        if gripper_applied and not hasattr(outcome, "gripper_applied_ctrl"):
            gripper_applied_ctrl = gripper_ctrl
        if gripper_applied_ctrl is not None:
            try:
                confirmed_ctrl = np.asarray(gripper_applied_ctrl)
                if confirmed_ctrl.ndim != 0:
                    raise ValueError("gripper confirmation must be scalar")
                gripper_applied_ctrl = float(confirmed_ctrl)
            except Exception:
                gripper_applied_ctrl = None
            if (gripper_applied_ctrl is None or
                    not np.isfinite(gripper_applied_ctrl)):
                gripper_applied = False
                gripper_applied_ctrl = None
        self._write(
            audit,
            "dispatch",
            raw_action=np.asarray(action, dtype=np.float32).tolist(),
            joint_target=joints.tolist(),
            gripper_ctrl=gripper_ctrl,
            would_send=self.mode is RunMode.DRY_RUN,
            backend_ok=bool(ok),
            message=message,
            gripper_applied=gripper_applied,
            gripper_permission=gripper_permission,
            gripper_applied_ctrl=gripper_applied_ctrl,
        )
        if not ok:
            raise StopRun(f"backend_rejected: {message}")
        update_gripper = getattr(self.state_reader, "set_gripper_closedness", None)
        if (gripper_applied and gripper_applied_ctrl is not None and
                callable(update_gripper)):
            update_gripper(gripper_applied_ctrl / 255.0)

    def _hold(self, audit, state):
        """Keep the watchdog alive; holds are never gripper commands."""
        ok = self.backend.hold(state[:6], None)
        self._write(audit, "hold", gripper_ctrl=None, backend_ok=ok is not False)
        if ok is False:
            raise StopRun("backend_rejected: watchdog keepalive failed")

    def _write(self, audit, event, **payload):
        audit.write(
            {
                "event": event,
                "monotonic_ns": self.monotonic_ns(),
                "mode": self.mode.value,
                "would_send": self.mode is RunMode.DRY_RUN,
                **payload,
            }
        )
