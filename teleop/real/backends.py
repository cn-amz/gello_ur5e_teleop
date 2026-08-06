"""Teleop backends — one interface, three destinations for a joint target.

    SimBackend     MuJoCo only. Byte-for-byte the previous behaviour.
    RealBackend    UR5e over RTDE + DH AG-100, every target through SafetyFilter.
    MirrorBackend  Both, so the simulation previews what the robot was sent.

The teleop loop in gello_teleop.py owns the GELLO read, the joint mapping, and
the engagement state machine; it does not know which of these it is driving.

Why MirrorBackend is more than a viewer: the simulation runs the *filtered*
target, the same value that went to servoJ. Divergence between the MuJoCo arm
and the physical arm is then a real signal — a mismatched joint convention, a
protective stop, a robot refusing to track — rather than a rendering artifact.
Mirror also supplies the forward kinematics the safety filter's TCP floor
check needs, which is why it is the recommended real-hardware mode.
"""

from dataclasses import dataclass
import time

import numpy as np

try:
    from . import config
    from .safety import SafetyFilter
except ImportError:
    import config
    from safety import SafetyFilter


def _validated_gripper_ctrl(gripper_ctrl):
    try:
        value = np.asarray(gripper_ctrl)
        if value.ndim != 0:
            return None
        ctrl = float(value)
    except Exception:
        return None
    if not np.isfinite(ctrl):
        return None
    return float(np.clip(ctrl, 0.0, 255.0))


@dataclass(frozen=True)
class BackendStepResult:
    """Outcome of one backend command, preserving gripper truth separately.

    ``ok`` only says that the command stream may continue: a safety-filter
    hold is therefore ``ok=True``.  ``gripper_applied`` says whether this
    target has an acknowledged physical (or immediate simulated) write that
    has not previously been reported, and is what policy-state feedback must
    use.  Iteration preserves the legacy ``ok, message = backend.step(...)``
    call sites.
    """

    ok: bool
    message: str
    gripper_applied: bool = False
    gripper_permission: str = "normal"
    gripper_applied_ctrl: float | None = None
    filtered_joint_target: np.ndarray | None = None
    filter_clamped: tuple[str, ...] = ()
    filter_reason: str = ""

    def __iter__(self):
        yield self.ok
        yield self.message


class TeleopBackend:
    """Interface every backend implements.

    Lifecycle:
        connect() → get_current_joints() → engage(q) → [step(...)]* → close()
    """

    name = "base"
    #: True when the backend can command a physical robot. Drives the
    #: stricter engagement rules in the teleop loop.
    is_real = False

    def connect(self):
        raise NotImplementedError

    def attach_viewer(self, viewer):
        """Receive the MuJoCo viewer, if this backend renders one."""

    def get_current_joints(self):
        """Where the controlled arm is right now (rad, sim convention)."""
        raise NotImplementedError

    def engage(self, q):
        """Called once when teleop takes control, with the starting pose."""

    def disengage(self):
        """Called when teleop gives up control. Must leave the arm stopped."""

    def step(self, joint_target, gripper_ctrl):
        """Apply one command.

        Args:
            joint_target: 6 joint positions (rad), or None to hold
            gripper_ctrl: 0-255, Robotiq convention (0 open, 255 closed)

        Returns:
            ``BackendStepResult``.  It supports ``ok, message = ...``;
            ``ok=False`` asks the teleop loop to disengage.
        """
        raise NotImplementedError

    def hold(self, q, gripper_ctrl=None):
        """Keep the arm where it is; ``None`` is explicitly no gripper write."""

    def sync_view(self):
        """Refresh any visualisation. Called once per loop iteration."""

    def start_loop(self):
        """Last call before the control loop's first iteration.

        Real backends arm the RTDE watchdog here rather than in connect(),
        because everything between the two (GELLO setup, viewer launch) would
        otherwise starve it. Nothing to do for the simulation.
        """

    def is_running(self):
        """False when the backend wants the loop to exit (window closed)."""
        return True

    def status_line(self):
        """Short diagnostic string for the terminal status output."""
        return ""

    def close(self):
        raise NotImplementedError


class SimBackend(TeleopBackend):
    """MuJoCo-only backend — the original behaviour, unchanged.

    Wraps the GelloTeleop instance's model/data rather than owning them, so
    the scene setup, re-parenting and viewer stay exactly where they were.
    """

    name = "sim"
    is_real = False

    def __init__(self, sim):
        self.sim = sim          # the GelloTeleop instance
        self.viewer = None

    def attach_viewer(self, viewer):
        self.viewer = viewer

    def connect(self):
        return True

    def get_current_joints(self):
        return self.sim.data.qpos[self.sim.joint_qpos_ids].copy()

    def step(self, joint_target, gripper_ctrl):
        if joint_target is not None:
            for i, t in enumerate(joint_target):
                self.sim.data.ctrl[self.sim.actuator_ids[i]] = t
        raw_gripper_ctrl = gripper_ctrl
        gripper_ctrl = _validated_gripper_ctrl(gripper_ctrl)
        gripper_permission = (
            "blocked" if raw_gripper_ctrl is not None and gripper_ctrl is None
            else "normal"
        )
        if gripper_ctrl is not None:
            self.sim.data.ctrl[self.sim.gripper_actuator_id] = float(gripper_ctrl)
        self.sim.physics_step()
        return BackendStepResult(
            True,
            "ok",
            gripper_ctrl is not None,
            gripper_permission=gripper_permission,
            gripper_applied_ctrl=(
                float(gripper_ctrl) if gripper_ctrl is not None else None
            ),
        )

    def hold(self, q, gripper_ctrl=None):
        # MuJoCo position actuators default to ctrl=0, so the home pose has
        # to be re-asserted every frame or the arm sags. See
        # .agents/gello-teleop.md rule 4.
        for i, t in enumerate(q):
            self.sim.data.ctrl[self.sim.actuator_ids[i]] = t
        gripper_ctrl = _validated_gripper_ctrl(gripper_ctrl)
        if gripper_ctrl is not None:
            self.sim.data.ctrl[self.sim.gripper_actuator_id] = float(gripper_ctrl)
        self.sim.physics_step()
        return True

    def sync_view(self):
        if self.viewer is not None:
            self.viewer.sync()

    def is_running(self):
        return self.viewer is None or self.viewer.is_running()

    def close(self):
        return


class RealBackend(TeleopBackend):
    """UR5e over RTDE plus the DH AG-100, with mandatory safety filtering.

    Every joint target passes through SafetyFilter before servoJ. Nothing in
    this class exposes an unfiltered path to the robot.

    Args:
        ip: robot address
        dry_run: run the whole chain but never send motion commands
        use_gripper: attach the DH gripper (False to run the arm alone)
        fk_check: callable(q) -> TCP height in the base frame, for the
            filter's floor veto. make_backend() always supplies this from
            the loaded MuJoCo model; None is only for tests, and prints a
            warning because it disables a safety stage.
    """

    name = "real"
    is_real = True

    def __init__(self, ip=config.UR5E_IP, dry_run=False, use_gripper=True,
                 fk_check=None):
        self.ip = ip
        self.dry_run = dry_run
        self.use_gripper = use_gripper

        self.robot = None
        self.gripper = None
        self.filter = SafetyFilter(fk_check=fk_check)

        self._last_step_time = None
        self._last_health_check = 0.0
        self._last_gripper_ctrl = None
        self._last_gripper_applied_ctrl = None
        self.engaged = False

    def connect(self):
        from .ur5e_rtde import UR5eRTDE

        self.robot = UR5eRTDE(ip=self.ip, dry_run=self.dry_run)
        self.robot.connect()

        if self.filter.fk_check is None:
            print("[Safety] WARNING: no forward-kinematics source — the TCP "
                  "floor check is DISABLED.")
        else:
            print(f"[Safety] TCP floor check active at "
                  f"z >= {config.MIN_TCP_HEIGHT * 100:.0f}cm (base frame)")

        if self.use_gripper:
            from .dh_gripper import DHGripper

            self.gripper = DHGripper()
            try:
                self.gripper.connect()
                self.gripper.start_thread()
            except (ImportError, ConnectionError) as exc:
                print(f"[Gripper] Not available: {exc}")
                print("[Gripper] Continuing with the arm only")
                self.gripper = None
        return True

    def get_current_joints(self):
        return self.robot.get_joint_positions()

    @property
    def last_safe_joint_target(self):
        """Latest finite SafetyFilter target, copied for read-only auditing."""
        target = self.filter.prev_target
        if target is None:
            return None
        try:
            target = np.asarray(target, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if target.shape != (6,) or not np.all(np.isfinite(target)):
            return None
        return target.copy()

    def get_current_joint_velocities(self):
        """Return optional RTDE velocities in simulation joint convention."""
        if self.robot is None:
            return None
        get_velocities = getattr(self.robot, "get_joint_velocities", None)
        if not callable(get_velocities):
            return None
        return get_velocities()

    def start_loop(self):
        # Arms the RTDE watchdog. Separate from connect() on purpose: the
        # watchdog kills the control script when starved, so its clock must
        # not start until the loop is about to kick it every frame.
        if self.robot is not None:
            self.robot.arm_watchdog()

    def engage(self, q):
        """Seed the filter from the robot's measured pose and start timing."""
        self.filter.reset(self.robot.get_joint_positions())
        self._last_step_time = time.time()
        self._last_health_check = time.time()
        self.engaged = True

    def disengage(self):
        self.engaged = False
        if self.robot is not None:
            self.robot.servo_stop()

    def step(self, joint_target, gripper_ctrl):
        now = time.time()
        dt = config.CONTROL_DT
        if self._last_step_time is not None:
            measured = now - self._last_step_time
            # Trust the measured period only within a sane band; a scheduler
            # hiccup should not inflate the per-frame velocity budget.
            if 0.2 * config.CONTROL_DT < measured < 5.0 * config.CONTROL_DT:
                dt = measured
        self._last_step_time = now

        # Robot health, once a second. A protective stop mid-session must
        # end the command stream, not accumulate rejected targets.
        if now - self._last_health_check > 1.0:
            self._last_health_check = now
            ok, msg = self.robot.is_healthy()
            if not ok:
                return BackendStepResult(
                    False, f"robot not healthy: {msg}",
                    gripper_permission="blocked")

        result = self.filter.filter(joint_target, dt=dt, now=now)
        if result.disengage:
            return BackendStepResult(
                False, result.reason, gripper_permission="blocked")
        if result.target is not None:
            if not self.robot.servo_joints(result.target):
                return BackendStepResult(
                    False, "servoJ rejected by robot controller",
                    gripper_permission="blocked")
        else:
            # The filter withheld a target (stale input, a vetoed pose). That
            # is a hold, not a disconnect — but the watchdog cannot tell the
            # difference, so keep the script alive explicitly or a long hold
            # ends the session the same way a silent WAITING phase did.
            if not self.robot.keep_alive():
                return BackendStepResult(
                    False, "RTDE watchdog keepalive failed",
                    gripper_permission="blocked")

        gripper_ctrl = self._validated_gripper_ctrl(gripper_ctrl)
        if gripper_ctrl is None:
            gripper_permission = "blocked"
            gripper_applied_ctrl = None
        elif result.accepted:
            gripper_permission = "normal"
            gripper_applied_ctrl = self._apply_gripper(gripper_ctrl)
        elif result.allow_gripper_close:
            gripper_permission = "close_only"
            gripper_applied_ctrl = self._apply_gripper_close_only(gripper_ctrl)
        else:
            gripper_permission = "blocked"
            gripper_applied_ctrl = None
        return BackendStepResult(
            True,
            result.reason if not result.accepted else "ok",
            gripper_applied=gripper_applied_ctrl is not None,
            gripper_permission=gripper_permission,
            gripper_applied_ctrl=gripper_applied_ctrl,
            filtered_joint_target=(
                result.target.copy() if result.target is not None else None
            ),
            filter_clamped=tuple(result.clamped),
            filter_reason=result.reason,
        )

    def hold(self, q, gripper_ctrl=None):
        # No *motion* command: with no servoJ stream the controller holds the
        # arm itself. Re-asserting a target here would be the one path that
        # could move the robot before the operator has engaged.
        #
        # But the RTDE watchdog registered in connect() shuts the control
        # script down if it is starved, so sending literally nothing kills
        # teleop before it starts — measured on 2026-07-27: 12s of WAITING
        # left every subsequent servoJ refused (1187/1187) and raised a
        # protective stop. kick_alive() carries no target, so it keeps the
        # script up without moving the arm.
        if self.robot is not None and not self.robot.keep_alive():
            return False
        if gripper_ctrl is not None:
            gripper_ctrl = self._validated_gripper_ctrl(gripper_ctrl)
            if gripper_ctrl is not None:
                self._apply_gripper(gripper_ctrl)
        return True

    @staticmethod
    def _validated_gripper_ctrl(gripper_ctrl):
        return _validated_gripper_ctrl(gripper_ctrl)

    def _apply_gripper(self, gripper_ctrl):
        if self.gripper is None:
            return None
        ctrl = gripper_ctrl
        if self._last_gripper_ctrl is None or \
                abs(ctrl - self._last_gripper_ctrl) > 1.0:
            self._last_gripper_ctrl = ctrl
        ctrl = self._last_gripper_ctrl
        acknowledged = bool(self.gripper.set_from_ctrl_255(ctrl))
        if acknowledged and (self._last_gripper_applied_ctrl is None or
                             abs(ctrl - self._last_gripper_applied_ctrl) > 1.0):
            self._last_gripper_applied_ctrl = ctrl
            return ctrl
        return None

    def _apply_gripper_close_only(self, gripper_ctrl):
        ctrl = gripper_ctrl
        previous = 0.0 if self._last_gripper_ctrl is None else self._last_gripper_ctrl
        if ctrl < previous:
            return None
        if ctrl <= previous + 1.0:
            if self._last_gripper_ctrl is None:
                return None
            return self._apply_gripper(previous)
        return self._apply_gripper(ctrl)

    def status_line(self):
        # servo= is the count that actually left for the robot. Without it the
        # filter stats look identical whether servoJ ran or not, which makes
        # "the simulation moves but the arm does not" hard to place: in mirror
        # mode the sim is fed filter.prev_target, so it moves on a healthy
        # filter even if nothing reached the controller.
        line = self.filter.summary()
        if self.robot is not None:
            line += f" servo={self.robot.servo_count}"
            if self.robot.servo_reject_count:
                line += f" REJECTED={self.robot.servo_reject_count}"
            # kick=0 with a nonzero REJECTED means the watchdog starved during
            # WAITING — the failure this counter exists to make visible.
            line += f" kick={self.robot.kick_count}"
            if self.robot.dry_run:
                line += " (DRY RUN — no motion sent)"
        return line

    def close(self):
        if self.gripper is not None:
            self.gripper.disconnect()
            self.gripper = None
        if self.robot is not None:
            self.robot.disconnect()
            self.robot = None


class MirrorBackend(TeleopBackend):
    """Drive the real robot and mirror the filtered target into MuJoCo.

    The recommended real-hardware mode. It provides:

      - a live preview of exactly what servoJ received
      - the forward kinematics the safety floor check needs
      - a visual cross-check of the sim/real joint convention

    The simulation is fed the *filtered* target. If the MuJoCo arm and the
    physical arm disagree, something real is wrong.
    """

    name = "mirror"
    is_real = True

    def __init__(self, sim, ip=config.UR5E_IP, dry_run=False,
                 use_gripper=True):
        self.sim = SimBackend(sim)
        self.real = RealBackend(ip=ip, dry_run=dry_run,
                                use_gripper=use_gripper,
                                fk_check=sim.tcp_height_for_joints)

    @property
    def robot(self):
        return self.real.robot

    @property
    def gripper(self):
        return self.real.gripper

    @property
    def filter(self):
        return self.real.filter

    @property
    def last_safe_joint_target(self):
        return self.real.last_safe_joint_target

    def attach_viewer(self, viewer):
        self.sim.attach_viewer(viewer)

    def connect(self):
        self.real.connect()
        self.sim.connect()
        return True

    def get_current_joints(self):
        """The robot is authoritative — the simulation only follows it."""
        return self.real.get_current_joints()

    def get_current_joint_velocities(self):
        return self.real.get_current_joint_velocities()

    def start_loop(self):
        self.real.start_loop()

    def engage(self, q):
        self.real.engage(q)
        self.sim.engage(q)

    def disengage(self):
        self.real.disengage()

    def step(self, joint_target, gripper_ctrl):
        outcome = self.real.step(joint_target, gripper_ctrl)
        ok, msg = outcome
        gripper_applied = bool(getattr(outcome, "gripper_applied", ok and msg == "ok"))
        gripper_applied_ctrl = getattr(outcome, "gripper_applied_ctrl", None)
        # Mirror what the filter actually passed to the robot, not the raw
        # request — that is the whole point of this mode.
        sent = self.real.filter.prev_target
        self.sim.step(sent, gripper_applied_ctrl if gripper_applied else None)
        return BackendStepResult(
            ok, msg, gripper_applied, outcome.gripper_permission,
            gripper_applied_ctrl,
            getattr(outcome, "filtered_joint_target", None),
            getattr(outcome, "filter_clamped", ()),
            getattr(outcome, "filter_reason", ""))

    def hold(self, q, gripper_ctrl=None):
        ok = self.real.hold(q, gripper_ctrl)
        # Show the robot's measured pose while waiting, so the operator can
        # see the alignment they are being asked to achieve.
        try:
            measured = self.real.get_current_joints()
        except Exception:
            measured = q
        self.sim.hold(measured, gripper_ctrl)
        return ok

    def sync_view(self):
        self.sim.sync_view()

    def is_running(self):
        return self.sim.is_running()

    def status_line(self):
        return self.real.status_line()

    def close(self):
        self.real.close()
        self.sim.close()


def make_backend(target, sim, ip=config.UR5E_IP, dry_run=False,
                 use_gripper=True):
    """Build the backend named by `target` ('sim', 'real' or 'mirror').

    `real` still receives forward kinematics from the loaded MuJoCo model —
    the model is already in memory, and the TCP floor check is not worth
    giving up just because the viewer is not being shown. The difference
    between `real` and `mirror` is the visualisation, not the safety.
    """
    if target == "sim":
        return SimBackend(sim)
    if target == "real":
        return RealBackend(ip=ip, dry_run=dry_run, use_gripper=use_gripper,
                           fk_check=sim.tcp_height_for_joints)
    if target == "mirror":
        return MirrorBackend(sim, ip=ip, dry_run=dry_run,
                             use_gripper=use_gripper)
    raise ValueError(f"unknown target {target!r} "
                     f"(expected sim, real or mirror)")
