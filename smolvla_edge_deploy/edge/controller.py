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
    SIMULATION = "simulation"


class RunState(str, Enum):
    INIT = "init"
    WAITING = "waiting"
    ARMED = "armed"
    STOPPED = "stopped"


class StopRun(RuntimeError):
    """Intentional fail-closed terminal condition."""


# The two ONNX graphs are ~1.6 GB combined.  On a cold CUDA context, loading
# both graphs and running the reference warmup can exceed ten seconds even
# though the provider is healthy.  This gate still prevents RTDE connection
# before the worker is ready, but avoids treating slow model initialization as
# a CUDA failure.
DEFAULT_WORKER_STARTUP_TIMEOUT_NS = 60_000_000_000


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
        worker_startup_timeout_ns=DEFAULT_WORKER_STARTUP_TIMEOUT_NS,
        worker_startup_poll_ns=50_000_000,
        stop_requested=lambda: False,
        diagnostic_servo_hold=False,
        runtime_package=None,
        inference_period_points=1,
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
        self.diagnostic_servo_hold = bool(diagnostic_servo_hold)
        self.runtime_package = runtime_package
        self.inference_period_points = max(1, int(inference_period_points))
        self.runtime_package_shutdown_status = None
        self._servo_hold_target = None
        self._next_request_id = 1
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
        last_inference_submit_tick = None
        next_deadline_ns = None
        has_selectable_action = False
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
                    rtc_support = getattr(self.worker, "rtc_support", {})
                    print(
                        "[Autonomy] model_mode="
                        + ("rtc" if rtc_support.get("model_rtc") else "legacy")
                    )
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
                    safe_target = getattr(self.backend, "last_safe_joint_target", None)
                    try:
                        safe_target = np.asarray(safe_target, dtype=np.float64)
                    except (TypeError, ValueError):
                        safe_target = None
                    if (safe_target is None or safe_target.shape != (6,) or
                            not np.all(np.isfinite(safe_target))):
                        safe_target = state[:6]
                    self._servo_hold_target = safe_target.copy()
                    self.scheduler.seed(safe_target, at_ns=now_ns)
                    if self.mode in (RunMode.EXECUTING, RunMode.SIMULATION):
                        self.backend.start_loop()
                    self.state = RunState.ARMED
                    start_ns = now_ns
                    self._write(audit, "state", state=self.state.value)
                request_id = self._next_request_id
                self._next_request_id += 1
                request = InferenceRequest(
                    observation=observation,
                    # A synchronous source (MuJoCo renderer) can finish an
                    # image after this control tick began.  The inference
                    # deadline starts only once a complete observation exists.
                    requested_ns=observation.observed_ns,
                    request_id=request_id,
                )
                inference_due = (
                    last_inference_submit_tick is None
                    or tick - last_inference_submit_tick >= self.inference_period_points
                )
                if inference_due:
                    self.worker.submit(request)
                    last_inference_submit_tick = tick
                    if pending_since_ns is None:
                        pending_since_ns = observation.observed_ns
                result = self.worker.take_result()
                # Work submitted above can stall (or simply be descheduled)
                # after the tick began.  Safety and action timing must use
                # the instant immediately before selecting the servo target.
                dispatch_ns = self.monotonic_ns()
                if result is not None:
                    if self.runtime_package is not None:
                        try:
                            self.runtime_package.record_inference(
                                result,
                                dispatch_ns=dispatch_ns,
                                image_enqueued=bool(
                                    getattr(result, "image_enqueued", False)
                                ),
                            )
                        except Exception:
                            pass
                    latency_ns = dispatch_ns - result.observed_ns
                    if latency_ns > self.max_sensor_to_result_ns:
                        raise StopRun("inference_timeout")
                    publication = None
                    if self.diagnostic_servo_hold:
                        pending_since_ns = None
                    else:
                        try:
                            publication = self.scheduler.publish(result, dispatch_ns)
                        except InvalidActionChunk as exc:
                            raise StopRun(f"invalid_action_chunk: {exc}") from exc
                        except StaleActionChunk as exc:
                            raise StopRun(f"stale_action_chunk: {exc}") from exc
                        if publication is not None:
                            pending_since_ns = None
                            has_selectable_action = True
                    self._write_inference_result(
                        audit,
                        result,
                        latency_ns=latency_ns,
                        dispatch_ns=dispatch_ns,
                        publication=publication,
                    )
                if self.diagnostic_servo_hold:
                    if (pending_since_ns is not None and
                            dispatch_ns - pending_since_ns >
                            self.max_sensor_to_result_ns):
                        raise StopRun("inference_timeout")
                    self._dispatch_servo_hold(audit, measured_q=state[:6])
                else:
                    if has_selectable_action:
                        try:
                            selection = self.scheduler.next_action_at(dispatch_ns)
                        except StaleActionChunk as exc:
                            raise StopRun(f"stale_action_chunk: {exc}") from exc
                    else:
                        selection = None
                    if selection is None:
                        if (pending_since_ns is not None and
                                dispatch_ns - pending_since_ns >
                                self.max_sensor_to_result_ns):
                            raise StopRun("inference_timeout")
                        self._hold(audit, state)
                    else:
                        self._dispatch(
                            audit,
                            selection.action,
                            selection=selection,
                            measured_q=state[:6],
                        )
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
            worker_shutdown_status = None
            worker_shutdown_error = None
            try:
                worker_shutdown_status = self.worker.close()
            except Exception as exc:
                worker_shutdown_error = f"{type(exc).__name__}: {exc}"
            if self.runtime_package is None:
                self.backend.close()
                if audit_started:
                    try:
                        self._write(
                            audit,
                            "state",
                            state=self.state.value,
                            reason=reason,
                            worker_shutdown_error=worker_shutdown_error,
                        )
                    finally:
                        audit.close()
            else:
                try:
                    if audit_started:
                        self._write(
                            audit,
                            "state",
                            state=self.state.value,
                            reason=reason,
                            worker_shutdown_error=worker_shutdown_error,
                        )
                finally:
                    record_worker_shutdown = getattr(
                        self.runtime_package,
                        "record_worker_shutdown",
                        None,
                    )
                    if callable(record_worker_shutdown):
                        try:
                            record_worker_shutdown(
                                False
                                if worker_shutdown_error is not None
                                else worker_shutdown_status
                            )
                        except Exception:
                            pass
                    try:
                        self.runtime_package_shutdown_status = (
                            self.runtime_package.close(reason)
                        )
                    except Exception:
                        pass
                    package_status = self.runtime_package_shutdown_status
                    if (
                        audit_started
                        and package_status is not None
                        and (
                            bool(getattr(package_status, "timed_out", False))
                            or bool(getattr(package_status, "incomplete", False))
                        )
                    ):
                        try:
                            audit.write({
                                "event": "runtime_package_shutdown",
                                "monotonic_ns": self.monotonic_ns(),
                                "mode": self.mode.value,
                                "would_send": self.mode is RunMode.DRY_RUN,
                                "complete": bool(
                                    getattr(package_status, "complete", False)
                                ),
                                "timed_out": bool(
                                    getattr(package_status, "timed_out", False)
                                ),
                                "incomplete": bool(
                                    getattr(package_status, "incomplete", True)
                                ),
                            })
                        except Exception:
                            pass
                    self.backend.close()
                    if audit_started:
                        audit.close()
        return reason

    def _dispatch(self, audit, action, *, selection=None, measured_q=None):
        joints = np.asarray(action[:6], dtype=np.float64)
        gripper_ctrl = float(np.clip(action[6], 0.0, 1.0) * 255.0)
        outcome = self.backend.step(joints, gripper_ctrl)
        ok, message = outcome
        outcome_payload = self._outcome_audit_payload(outcome, ok)
        selection_payload = {
            "action_time_ns": None,
            "block_id": None,
            "outgoing_block_id": None,
            "blend_weight": None,
            "outgoing_joint_target": None,
            "incoming_joint_target": None,
        }
        if selection is not None:
            selection_payload.update(
                action_time_ns=selection.action_time_ns,
                block_id=selection.block_id,
                outgoing_block_id=selection.outgoing_block_id,
                blend_weight=selection.blend_weight,
                outgoing_joint_target=selection.outgoing_joint_target.tolist(),
                incoming_joint_target=selection.incoming_joint_target.tolist(),
            )
        self._write(
            audit,
            "dispatch",
            raw_action=np.asarray(action, dtype=np.float32).tolist(),
            joint_target=joints.tolist(),
            gripper_ctrl=gripper_ctrl,
            would_send=self.mode is RunMode.DRY_RUN,
            backend_ok=bool(ok),
            message=message,
            blended_joint_target=joints.tolist(),
            measured_q=self._finite_joint_vector(measured_q),
            measured_dq=self._optional_current_joint_velocities(),
            **selection_payload,
            **outcome_payload,
        )
        if not ok:
            raise StopRun(f"backend_rejected: {message}")
        update_gripper = getattr(self.state_reader, "set_gripper_closedness", None)
        if (outcome_payload["gripper_applied"] and
                outcome_payload["gripper_applied_ctrl"] is not None and
                callable(update_gripper)):
            update_gripper(outcome_payload["gripper_applied_ctrl"] / 255.0)

    def _dispatch_servo_hold(self, audit, *, measured_q=None):
        """Run the fixed diagnostic target through the normal backend path."""
        outcome = self.backend.step(self._servo_hold_target, None)
        ok, message = outcome
        target = self._finite_joint_vector(self._servo_hold_target)
        outcome_payload = self._outcome_audit_payload(outcome, ok)
        outcome_payload.update(
            gripper_applied=False,
            gripper_permission=None,
            gripper_applied_ctrl=None,
        )
        self._write(
            audit,
            "servo_hold_dispatch",
            raw_action=[*target, None],
            joint_target=target,
            gripper_ctrl=None,
            backend_ok=bool(ok),
            message=message,
            blended_joint_target=target,
            measured_q=self._finite_joint_vector(measured_q),
            measured_dq=self._optional_current_joint_velocities(),
            **outcome_payload,
        )
        if not ok:
            raise StopRun(f"backend_rejected: {message}")

    def _outcome_audit_payload(self, outcome, ok):
        """Extract backend verdict fields shared by policy and diagnostic sends."""
        # A field-less legacy result may continue arm control, but has no
        # gripper acknowledgement and therefore cannot advance policy state.
        gripper_applied = bool(getattr(outcome, "gripper_applied", False))
        gripper_permission = getattr(
            outcome, "gripper_permission", "normal" if ok else "blocked"
        )
        gripper_applied_ctrl = getattr(outcome, "gripper_applied_ctrl", None)
        if not gripper_applied or gripper_applied_ctrl is None:
            gripper_applied = False
            gripper_applied_ctrl = None
        else:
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
        try:
            filter_clamped = tuple(getattr(outcome, "filter_clamped", ()))
        except TypeError:
            filter_clamped = ()
        filter_reason = getattr(outcome, "filter_reason", "")
        if not isinstance(filter_reason, str):
            filter_reason = ""
        return {
            "gripper_applied": gripper_applied,
            "gripper_permission": gripper_permission,
            "gripper_applied_ctrl": gripper_applied_ctrl,
            "filtered_joint_target": self._finite_joint_vector(
                getattr(outcome, "filtered_joint_target", None)
            ),
            "filter_clamped": filter_clamped,
            "filter_reason": filter_reason,
        }

    def _write_inference_result(
        self, audit, result, *, latency_ns, dispatch_ns, publication
    ):
        cam1_captured_ns = self._optional_integer(
            getattr(result, "cam1_captured_ns", None)
        )
        cam2_captured_ns = self._optional_integer(
            getattr(result, "cam2_captured_ns", None)
        )
        payload = {
            "request_id": self._optional_integer(
                getattr(result, "request_id", None)
            ),
            "image_enqueued": bool(getattr(result, "image_enqueued", False)),
            "observed_ns": result.observed_ns,
            "finished_ns": result.finished_ns,
            "latency_ns": latency_ns,
            "dispatch_ns": dispatch_ns,
            "requested_ns": self._optional_integer(
                getattr(result, "requested_ns", None)
            ),
            "cam1_captured_ns": cam1_captured_ns,
            "cam2_captured_ns": cam2_captured_ns,
            "input_state": self._finite_state_vector(
                getattr(result, "input_state", None)
            ),
            "fixed_diffusion_noise_seed": getattr(
                result, "fixed_diffusion_noise_seed", None
            ),
            "noise_mode": (
                "fresh_per_inference"
                if getattr(result, "fixed_diffusion_noise_seed", None) is None
                else "fixed_per_worker"
            ),
            "rtc_used": bool(getattr(result, "rtc_used", False)),
            "inference_delay_steps": int(
                getattr(result, "inference_delay_steps", 0)
            ),
            "cam1_age_ns": (
                dispatch_ns - cam1_captured_ns
                if cam1_captured_ns is not None else None
            ),
            "cam2_age_ns": (
                dispatch_ns - cam2_captured_ns
                if cam2_captured_ns is not None else None
            ),
            "camera_skew_ns": (
                abs(cam1_captured_ns - cam2_captured_ns)
                if cam1_captured_ns is not None and cam2_captured_ns is not None
                else None
            ),
        }
        if publication is not None:
            payload.update(
                block_id=publication.block_id,
                first_action_index=publication.first_action_index,
                first_action_position=publication.first_action_position,
            )
        self._write(audit, "inference_result", **payload)

    def _hold(self, audit, state):
        """Keep the watchdog alive; holds are never gripper commands."""
        ok = self.backend.hold(state[:6], None)
        self._write(
            audit,
            "hold",
            gripper_ctrl=None,
            backend_ok=ok is not False,
            measured_q=self._finite_joint_vector(state[:6]),
            measured_dq=self._optional_current_joint_velocities(),
        )
        if ok is False:
            raise StopRun("backend_rejected: watchdog keepalive failed")

    @staticmethod
    def _finite_joint_vector(value):
        try:
            joints = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            return None
        return joints.tolist()

    @staticmethod
    def _finite_state_vector(value):
        try:
            state = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if state.shape != (7,) or not np.all(np.isfinite(state)):
            return None
        return state.tolist()

    @staticmethod
    def _optional_integer(value):
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return int(value)
        return None

    def _optional_current_joint_velocities(self):
        get_velocities = getattr(self.backend, "get_current_joint_velocities", None)
        if not callable(get_velocities):
            return None
        try:
            velocities = get_velocities()
        except Exception:
            return None
        return self._finite_joint_vector(velocities)

    def _write(self, audit, event, **payload):
        record = {
            "event": event,
            "monotonic_ns": self.monotonic_ns(),
            "mode": self.mode.value,
            "would_send": self.mode is RunMode.DRY_RUN,
            **payload,
        }
        audit.write(record)
        if self.runtime_package is not None:
            try:
                self.runtime_package.record_event(record)
            except Exception:
                pass
