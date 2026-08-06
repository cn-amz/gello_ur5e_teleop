"""UR5e RTDE wrapper — connection gating, controlled homing, servoJ streaming.

Design rules, in order of importance:

1. Connecting is gated, not best-effort. If the robot is not RUNNING, not in
   NORMAL safety mode, or not in Remote Control, connect() raises instead of
   warning. A teleop session that starts against a robot in a protective stop
   is worse than one that refuses to start.

2. Homing uses moveJ, never servoJ. servoJ has no path planning and applies
   full gain to whatever target it is given; using it to cross a large
   distance is how you get a protective stop. moveJ is speed/acceleration
   bounded by the controller itself.

3. Every exit path stops the robot. servoStop() then stopScript(), in a
   finally block, on normal exit, exception, and KeyboardInterrupt alike.

The dependencies (rtde_control, rtde_receive, dashboard_client) are imported
lazily so that `--target sim` runs on a machine without them.
"""

import socket
import time

import numpy as np

try:
    from . import config
except ImportError:
    import config


class RobotNotReady(RuntimeError):
    """Robot reachable but not in a state where control may be taken.

    Carries a remedy string because the fix is nearly always a specific
    action on the teach pendant, and printing it beats making the operator
    look it up.
    """

    def __init__(self, message, remedy=""):
        super().__init__(message)
        self.remedy = remedy


def probe_tcp(host, port, timeout=config.CONNECT_TIMEOUT):
    """Return True if a TCP connection to host:port succeeds.

    Used before constructing any RTDE object: ur_rtde blocks for a long
    time on an unreachable host, and a clear "cannot reach" beats a hang.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect((host, port))
        return True
    except (OSError, socket.timeout):
        return False
    finally:
        sock.close()


class UR5eRTDE:
    """Real UR5e joint-position control over RTDE.

    Args:
        ip: robot controller address
        frequency: servoJ command rate (Hz)
        dry_run: when True, run the full connect/verify path and compute
            every target, but never actually call servoJ or moveJ. This is
            the last check before trusting the filter on hardware.
    """

    def __init__(self, ip=config.UR5E_IP, frequency=config.CONTROL_FREQUENCY,
                 dry_run=False):
        self.ip = ip
        self.frequency = frequency
        self.dt = 1.0 / frequency
        self.dry_run = dry_run

        self.control = None
        self.receive = None
        self.dashboard = None
        self.connected = False

        # Populated by connect() so callers can report what they attached to
        self.robot_model = ""
        self.serial_number = ""
        self.polyscope_version = ""

        self._servo_count = 0
        self._servo_reject_count = 0
        self._kick_count = 0
        self._watchdog_armed = False
        self._last_sent = None

    # ── Connection ───────────────────────────────────────────────

    def connect(self, skip_remote_check=False):
        """Connect and verify the robot is ready for external control.

        Raises:
            ConnectionError: host or RTDE port unreachable
            RobotNotReady: reachable but in the wrong mode
            ImportError: ur_rtde not installed in this environment
        """
        try:
            import dashboard_client
            import rtde_control
            import rtde_receive
        except ImportError as exc:
            raise ImportError(
                f"ur_rtde is not installed in this environment ({exc}). "
                "Real-hardware teleop requires the 'smolvla_ur5e' conda env."
            ) from exc

        # ── 1. Reachability ──────────────────────────────────────
        if not probe_tcp(self.ip, config.PORT_RTDE):
            raise ConnectionError(
                f"Cannot reach UR5e RTDE at {self.ip}:{config.PORT_RTDE}. "
                f"Check: robot powered on, ethernet cable, host NIC has an "
                f"address on the same subnet, and the IP matches the teach "
                f"pendant (Settings → System → Network)."
            )
        print(f"[UR5e] RTDE port reachable at {self.ip}:{config.PORT_RTDE}")

        # ── 2. Dashboard state ───────────────────────────────────
        # Queried before RTDEControlInterface because the control interface
        # uploads a script, and doing that to a robot in a protective stop
        # produces a confusing failure.
        self.dashboard = dashboard_client.DashboardClient(self.ip)
        self.dashboard.connect()

        self.robot_model = self.dashboard.getRobotModel()
        self.serial_number = self.dashboard.getSerialNumber()
        self.polyscope_version = self.dashboard.polyscopeVersion()
        mode = self.dashboard.robotmode()
        safety = self.dashboard.safetymode()
        print(f"[UR5e] {self.robot_model} sn={self.serial_number} "
              f"PolyScope {self.polyscope_version}")
        print(f"[UR5e] robotmode={mode}  safetymode={safety}")

        if "RUNNING" not in mode.upper():
            raise RobotNotReady(
                f"Robot is not RUNNING (robotmode={mode})",
                remedy="On the teach pendant: power on the arm and release "
                       "the brakes (Initialize → Start).")

        if "NORMAL" not in safety.upper():
            # Each safety state needs a different action, and a protective stop
            # in particular cannot be cleared over the network — UR requires
            # physical acknowledgement on the pendant. Saying only "not NORMAL"
            # sends the operator looking for a software fix that does not exist.
            up = safety.upper()
            if "PROTECTIVE_STOP" in up:
                remedy = (
                    "This cannot be cleared remotely — UR requires "
                    "acknowledgement on the pendant.\n"
                    "  1. Read the stop reason shown on the pendant screen; "
                    "the error code identifies the cause.\n"
                    "  2. Press 'Unlock protective stop' (greyed out for ~5s "
                    "until the arm has settled).\n"
                    "  3. Common causes: payload not configured for a mounted "
                    "gripper, a pose against a joint limit, or a fieldbus "
                    "input configured for a device that is not connected "
                    "(C207A0 — check Installation > Fieldbus).")
            elif "EMERGENCY" in up or "ROBOT_EMERGENCY" in up:
                remedy = ("Release the e-stop button, then press "
                          "'Restart Safety System' on the pendant.")
            elif "VIOLATION" in up or "FAULT" in up:
                remedy = ("A safety system fault. Restart the controller from "
                          "the pendant; if it persists it is a hardware or "
                          "safety-configuration problem, not a teleop one.")
            else:
                remedy = ("Clear the stop on the teach pendant before "
                          "starting teleop.")
            raise RobotNotReady(
                f"Safety mode is not NORMAL (safetymode={safety})",
                remedy=remedy)

        # ── 3. Remote control ────────────────────────────────────
        # Without this, ur_rtde cannot upload its control script. The check
        # is skippable only because Remote Control does not exist on older
        # CB3 controllers.
        if not skip_remote_check:
            try:
                if not self.dashboard.isInRemoteControl():
                    raise RobotNotReady(
                        "Robot is in Local control mode",
                        remedy="On the teach pendant, top-right dropdown: "
                               "switch Local → Remote Control.")
            except RobotNotReady:
                raise
            except Exception as exc:
                print(f"[UR5e] Remote-control check unavailable ({exc}) — "
                      f"continuing")

        # ── 4. RTDE interfaces ───────────────────────────────────
        self.receive = rtde_receive.RTDEReceiveInterface(self.ip, self.frequency)
        print(f"[UR5e] Receive interface up @ {self.frequency:.0f} Hz")

        if self.dry_run:
            print("[UR5e] DRY RUN — control interface not created, "
                  "no motion commands will be sent")
        else:
            self.control = rtde_control.RTDEControlInterface(
                self.ip, self.frequency)
            # NOT setWatchdog() here. ur_rtde recommends arming it right
            # after construction, but its starvation action is to shut the
            # control script down, and connect() returns long before the
            # control loop starts feeding it: connecting GELLO alone takes
            # 387ms (scan_bus 282 + torque_disable 101), almost 4x the 100ms
            # tolerance. Arming here killed the script before the operator
            # had even pressed engage — see arm_watchdog() and §9.11.
            print("[UR5e] Control interface up (watchdog armed at loop start)")

        self.connected = True
        q = self.get_joint_positions()
        print(f"[UR5e] Current q (deg): "
              f"{' '.join(f'{np.degrees(v):7.2f}' for v in q)}")
        return q

    def disconnect(self):
        """Stop the robot and release every interface. Safe to call twice."""
        if self.control is not None:
            try:
                self.control.servoStop()
            except Exception as exc:
                print(f"[UR5e] servoStop failed: {exc}")
            try:
                self.control.stopScript()
            except Exception as exc:
                print(f"[UR5e] stopScript failed: {exc}")
            try:
                self.control.disconnect()
            except Exception:
                pass
            self.control = None

        for name in ("receive", "dashboard"):
            obj = getattr(self, name)
            if obj is not None:
                try:
                    obj.disconnect()
                except Exception:
                    pass
                setattr(self, name, None)

        if self.connected:
            print("[UR5e] Disconnected")
        self.connected = False

    # ── State ────────────────────────────────────────────────────

    def get_joint_positions(self):
        """Measured joint positions (rad), converted to the sim convention."""
        q = np.asarray(self.receive.getActualQ(), dtype=np.float64)
        return q * config.SIM_TO_REAL_SIGN + config.SIM_TO_REAL_OFFSET

    def get_joint_velocities(self):
        qd = np.asarray(self.receive.getActualQd(), dtype=np.float64)
        return qd * config.SIM_TO_REAL_SIGN

    def get_tcp_pose(self):
        """Measured TCP pose [x, y, z, rx, ry, rz] in the base frame."""
        return np.asarray(self.receive.getActualTCPPose(), dtype=np.float64)

    def is_healthy(self):
        """Check the robot is still in a controllable state.

        Returns (ok, message). Called once per second during teleop — a
        protective stop mid-session must stop the command stream rather
        than pile up rejected targets.
        """
        if self.receive is None:
            return False, "receive interface gone"
        try:
            mode = self.receive.getRobotMode()
            safety = self.receive.getSafetyMode()
        except Exception as exc:
            return False, f"state read failed: {exc}"

        if mode != config.ROBOT_MODE_RUNNING:
            return False, (f"robot mode "
                           f"{config.ROBOT_MODE_NAMES.get(mode, mode)}")
        if safety != config.SAFETY_MODE_NORMAL:
            return False, (f"safety mode "
                           f"{config.SAFETY_MODE_NAMES.get(safety, safety)}")
        return True, "ok"

    # ── Motion ───────────────────────────────────────────────────

    def move_to_joints(self, q, speed=config.MOVEJ_SPEED,
                       acceleration=config.MOVEJ_ACCELERATION):
        """Controlled point-to-point move. Blocks until the target is reached.

        This is the only sanctioned way to cross a large joint distance —
        see rule 2 in the module docstring.
        """
        q = np.asarray(q, dtype=np.float64)
        real_q = (q - config.SIM_TO_REAL_OFFSET) / config.SIM_TO_REAL_SIGN

        current = self.get_joint_positions()
        max_delta = np.degrees(np.abs(q - current).max())
        print(f"[UR5e] moveJ to {' '.join(f'{np.degrees(v):.1f}' for v in q)} "
              f"(largest joint change {max_delta:.1f}°) @ {speed} rad/s")

        if self.dry_run:
            print("[UR5e] DRY RUN — moveJ not sent")
            return True
        return self.control.moveJ(real_q.tolist(), speed, acceleration)

    def servo_joints(self, q):
        """Stream one joint target. Must already have passed SafetyFilter.

        Never call this with a raw GELLO reading — see safety.py and the
        rules in .agents/gello-teleop.md.
        """
        q = np.asarray(q, dtype=np.float64)
        real_q = (q - config.SIM_TO_REAL_OFFSET) / config.SIM_TO_REAL_SIGN
        self._last_sent = q.copy()

        if self.dry_run:
            self._servo_count += 1
            return True

        if self.control is None:
            # Would otherwise be an AttributeError deep in the control loop.
            self._servo_reject_count += 1
            print("\n[UR5e] servoJ skipped: no control interface")
            return False

        ok = self.control.servoJ(
            real_q.tolist(), 0.0, 0.0, self.dt,
            config.SERVOJ_LOOKAHEAD_TIME, config.SERVOJ_GAIN)

        # servoJ returns False when the controller declines the command (script
        # not running, RTDE desync). Silently dropping that return value made a
        # non-moving arm indistinguishable from a healthy one, so count it and
        # say so once — not every frame, which would flood the loop at 50 Hz.
        if ok:
            self._servo_count += 1
        else:
            self._servo_reject_count += 1
            if self._servo_reject_count == 1:
                running = "unknown"
                try:
                    running = str(self.control.isProgramRunning())
                except Exception:
                    pass
                print("\n[UR5e] servoJ REJECTED by the controller. The arm "
                      "will not move.\n"
                      f"  isProgramRunning={running}  "
                      f"watchdog kicks={self._kick_count}\n"
                      "  If isProgramRunning is False the RTDE control "
                      "script has shut down. The usual cause is watchdog "
                      "starvation: a phase that sends no RTDE input for "
                      f"longer than {1.0 / config.WATCHDOG_MIN_FREQUENCY:.1f}s "
                      "(see UR5eRTDE.keep_alive).\n"
                      "  Otherwise: another program (pendant, URCap, a second "
                      "RTDE client) may hold control — stop the pendant "
                      "program, then restart teleop.")
        return ok

    def arm_watchdog(self):
        """Register the RTDE watchdog. Call once, immediately before the loop.

        Deliberately not in connect(). The watchdog's starvation action is to
        shut the control script down, so the clock must not start until
        something is actually feeding it every frame. Arming it in connect()
        meant the ~387ms of GELLO setup that follows (scan_bus 282ms,
        torque_disable 101ms) already overran the 100ms tolerance, and every
        later kick was aimed at a script that had already exited — kicks
        counted up while isProgramRunning stayed False.
        """
        if self.dry_run or self.control is None:
            return False
        self.control.setWatchdog(config.WATCHDOG_MIN_FREQUENCY)
        self._watchdog_armed = True
        print(f"[UR5e] Watchdog armed @ {config.WATCHDOG_MIN_FREQUENCY:.0f} Hz "
              f"(tolerance {1000.0 / config.WATCHDOG_MIN_FREQUENCY:.0f}ms)")
        return True

    def keep_alive(self):
        """Kick the RTDE watchdog without commanding any motion.

        Must be called every frame of the WAITING phase. The watchdog is
        registered in connect(), and its documented action on starvation is
        to *shut down the control script* — so a WAITING phase that sends
        nothing at all kills the script within 1/WATCHDOG_MIN_FREQUENCY
        seconds. Every servoJ after that is refused, and on this controller
        the shutdown also raised a PROTECTIVE_STOP.

        Measured 2026-07-27: watchdog @10Hz, 12s silent gap ->
        isProgramRunning False, then 30/30 servoJ rejected. With this kick
        at the loop rate the script stays up and the arm does not move
        (0.0000 deg over the same gap).

        This is the one command the WAITING phase may send, because it
        carries no target: it cannot move the robot. Do not "simplify" it
        into a servoJ at the measured pose — that is a motion command, and
        it would drive the arm before the operator has engaged.
        """
        if self.dry_run or self.control is None:
            return True
        if not self._watchdog_armed:
            # Nothing to kick yet. Silent by design: arm_watchdog() is called
            # by the control loop, so a few frames may legitimately precede it.
            return True
        try:
            self.control.kickWatchdog()
            self._kick_count += 1
            return True
        except Exception as exc:
            if self._kick_count == 0:
                print(f"\n[UR5e] kickWatchdog failed: {exc}")
            return False

    @property
    def kick_count(self):
        """Watchdog kicks sent while waiting. Should be nonzero before engage."""
        return self._kick_count

    @property
    def servo_count(self):
        """Commands the controller accepted. 0 while the arm is not moving."""
        return self._servo_count

    @property
    def servo_reject_count(self):
        return self._servo_reject_count

    def servo_stop(self):
        """Decelerate to a stop, leaving the control script running.

        Used for soft disengage (ESC, stale input, health failure) so the
        operator can re-engage without reconnecting.
        """
        if self.control is not None and not self.dry_run:
            try:
                self.control.servoStop()
            except Exception as exc:
                print(f"[UR5e] servoStop failed: {exc}")

    # ── Loop timing ──────────────────────────────────────────────

    def init_period(self):
        """Mark the start of a control period (pair with wait_period).

        Returns the controller's own period token when a control interface
        exists, otherwise a plain wall-clock timestamp so the dry-run and
        sim paths keep the same loop shape.
        """
        if self.control is not None and not self.dry_run:
            return self.control.initPeriod()
        return time.time()

    def wait_period(self, t_start):
        """Sleep so the loop runs at exactly the control frequency."""
        if self.control is not None and not self.dry_run:
            self.control.waitPeriod(t_start)
            return
        # Dry-run / no-control fallback: t_start is a wall-clock float.
        remaining = self.dt - (time.time() - float(t_start))
        if remaining > 0:
            time.sleep(remaining)

    # ── Context manager ──────────────────────────────────────────
    # Guarantees rule 3: the robot is stopped even on an exception.

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.disconnect()
        return False


if __name__ == "__main__":
    print(__doc__)
    print("Read-only diagnostics: python -m teleop.real.check_hardware")
