"""
GELLO → UR5e Teleoperation (simulation, real hardware, or both)

Reads joint angles from the physical GELLO arm (Dynamixel motors) and drives
a simulated UR5e in MuJoCo, a real UR5e over RTDE, or both at once.

Usage:
    python gello_teleop.py                     # MuJoCo only (default)
    python gello_teleop.py --target mirror     # real UR5e + MuJoCo preview
    python gello_teleop.py --target real       # real UR5e, no window
    python gello_teleop.py --target mirror --dry-run   # full chain, no motion

Controls (viewer window):
    Move the physical GELLO arm → UR5e follows
    [SPACE]    Engage teleop
    [ESC]/[X]  Disengage — the arm stops, GELLO can be repositioned
    [G]        Toggle gripper open / close (fallback when GELLO is absent)
    [C]        Toggle D435i wrist camera / free view
    Ctrl+C     Quit

Controls (--target real has no window — type into the terminal):
    [Enter]      Engage teleop
    x + [Enter]  Disengage
    q + [Enter]  Quit

Before any real-hardware session run the read-only diagnostics:

    python -m teleop.real.check_hardware

It verifies the network, robot mode, safety mode, Remote Control, GELLO read
rate and gripper bus without commanding any motion. Real hardware also needs
the teach pendant switched from Local to Remote Control, brakes released, and
safety mode NORMAL.

Real-mode limits (velocity, acceleration, joint margins, TCP floor) live in
teleop/real/config.py. Every real target passes through
teleop/real/safety.py:SafetyFilter — there is no unfiltered path.
"""

import argparse
import sys
import os
from pathlib import Path
import re
import threading
import time

import numpy as np
import mujoco
import mujoco.viewer

# Running ``python teleop/gello_teleop.py`` places teleop/ on sys.path but
# not necessarily the repository root.  The capture/calibration packages live
# beside teleop/, so make both module and script entry points equivalent.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from gello_driver import GelloArm, OPERATING_MODE
except ImportError:
    from teleop.gello_driver import GelloArm, OPERATING_MODE

# ── Paths ──────────────────────────────────────────────────────────
# Resolve relative to this script's location so it works from any CWD
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCENE_XML = os.path.join(_SCRIPT_DIR, "..", "scenes", "scene_ur5e_gripper.xml")

# ── Joint mapping ──────────────────────────────────────────────────
# GELLO joint index → UR5e joint index (0-5)
# Default: direct 1:1 mapping (GELLO order = UR5e order)
GELLO_TO_UR5E_MAP = [0, 1, 2, 3, 4, 5]

# Scale: multiply GELLO angle by this → UR5e angle (1.0 = 1:1)
JOINT_SCALES = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

# Offset (radians): rounded to pi multiples for clean calibration
# With JOINT_DIRECTIONS = [1, 1, -1, 1, -1, 1]
import math as _math

JOINT_OFFSETS = [
    -_math.pi,            # J0: UR5e -90° | GELLO ~88.7°   → offset -180°
    -3 * _math.pi / 2,    # J1: UR5e -90° | GELLO ~170.9°  → offset -270°
     0.0,                 # J2: UR5e -90° | GELLO ~-89.1°  dir=-1 → offset  0°
     _math.pi / 2,        # J3: UR5e -90° | GELLO ~-177.5° → offset  +90°
     _math.pi,            # J4: UR5e  90° | GELLO ~89.3°   dir → +1 → 89.3°×1 → offset +180°
    -_math.pi / 2,        # J5: UR5e   0° | GELLO ~90.4°   → offset  -90°
]

# UR5e home pose — set to match GELLO zero position (radians)
# GELLO zero: [88.7, 170.9, -89.1, -177.5, 89.3, 90.4]° → mapped UR5e:
UR5E_HOME = np.array([-_math.pi/2, -_math.pi/2, -_math.pi/2, -_math.pi/2, _math.pi/2, 0.0])

# Smoothing: 0=instant, 0.5=heavy filtering
SMOOTH_ALPHA = 0.03   # low-latency: 3% prev weight (~0.5ms lag at 60Hz)

# ── Safety engagement ──────────────────────────────────────────────
# GELLO has no torque — it starts in a collapsed pose. To prevent the
# simulated UR5e from snapping violently, we wait until the user moves
# GELLO close to UR5E_HOME before engaging teleop control.
ENGAGE_THRESHOLD = 0.30    # radians (~17°) — max deviation per joint
ENGAGE_RAMP_TIME = 1.0     # seconds for smooth blend-in after engage
ENGAGE_STATUS_INTERVAL = 0.5  # seconds between status prints

_TASK_NAME_RE = re.compile(r"[a-z][a-z0-9_]*\Z")


def validate_task_name(task):
    """Return a safe task directory name, or reject ambiguous labels."""
    if not isinstance(task, str) or not _TASK_NAME_RE.fullmatch(task):
        raise ValueError("task must match [a-z][a-z0-9_]* (lowercase English, "
                         "digits, and underscores only)")
    return task


def task_name_arg(task):
    """argparse adapter for :func:`validate_task_name`."""
    try:
        return validate_task_name(task)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc

# ── Gripper via J6 (motor 7) ──────────────────────────────────────
# Linear mapping: J6 angle → gripper ctrl (0=open, 255=closed)
GRIPPER_J6_OPEN_DEG = 27.9       # J6 angle (deg) at fully open
GRIPPER_J6_CLOSED_DEG = -34.9    # J6 angle (deg) at fully closed

class GelloTeleop:
    """GELLO teleoperation loop.

    Owns the GELLO read, the joint mapping, and the engagement state
    machine. Where the resulting targets go is the backend's business —
    see teleop/real/backends.py. With the default target ('sim') this is
    the original MuJoCo-only behaviour.
    """

    def __init__(self, scene_xml=SCENE_XML, target="sim", robot_ip=None,
                 dry_run=False, use_gripper=True):
        self.target = target
        self.headless = (target == "real")

        # Load model
        self.model = mujoco.MjModel.from_xml_path(scene_xml)
        self.data = mujoco.MjData(self.model)

        # UR5e joints (in qpos order)
        self.joint_names = [
            "shoulder_pan_joint", "shoulder_lift_joint",
            "elbow_joint", "wrist_1_joint",
            "wrist_2_joint", "wrist_3_joint",
        ]
        self.joint_qpos_ids = [
            self.model.joint(name).qposadr[0] for name in self.joint_names
        ]

        # UR5e actuators (in ctrl order)
        self.actuator_names = [
            "shoulder_pan", "shoulder_lift", "elbow",
            "wrist_1", "wrist_2", "wrist_3",
        ]
        self.actuator_ids = [
            self.model.actuator(name).id for name in self.actuator_names
        ]

        from teleop.sim_mounts import mount_ag95_at_flange, mount_d435i_aligned_to_park
        mount_ag95_at_flange(self.model)
        mount_d435i_aligned_to_park(self.model)

        # AG95 compatibility actuator, ctrlrange 0=open 255=closed.
        self.gripper_actuator_id = self.model.actuator("gripper_fingers").id

        # D435i camera ID (for switching view)
        self.d435i_camera_id = self.model.camera("d435i_rgb_camera").id

        print(f"[MuJoCo] {self.model.njnt} joints, {self.model.nu} actuators "
              f"(UR5e ×6 + AG95 ×1)")

        # A scratch MjData for kinematics queries, so the TCP floor check
        # never disturbs the simulation being rendered.
        self._fk_data = mujoco.MjData(self.model)
        base_id = self.model.body("base").id
        self._base_id = base_id
        self._tcp_site_id = self.model.site("gripper_pinch").id

        # Backend — created after the model exists, because real/mirror
        # borrow this model's forward kinematics for the TCP floor check.
        try:
            from teleop.real.backends import make_backend
            from teleop.real import config as real_config
        except ImportError:
            # Running as `python gello_teleop.py` from inside teleop/
            from real.backends import make_backend
            from real import config as real_config

        self.backend = make_backend(
            target, self,
            ip=robot_ip or real_config.UR5E_IP,
            dry_run=dry_run,
            use_gripper=use_gripper,
        )
        self.real_config = real_config

        # GELLO driver
        self.gello = GelloArm()
        self.gello_connected = False

        # State
        self.prev_angles = None
        self.gripper_closed = False            # toggle state for G key
        self.viewer = None
        self.recorder = None
        self.camera_stream = None
        self.external_camera_stream = None
        self.camera_preview = None
        self.state_sampler = None
        self._recording_prepared = False
        self._recording_output_root = None
        self._recording_task = None

    # ── Real-data collection ─────────────────────────────────────

    def _start_camera_streams(self, external_camera, preview=False):
        """Start RGB-D/UVC workers; callbacks never execute control logic."""
        from data_collection import D435iStream, ExternalCameraStream, DualCameraPreview
        if preview:
            self.camera_preview = DualCameraPreview()
            self.camera_preview.start()

        def wrist_callback(frame):
            if self.camera_preview is not None:
                self.camera_preview.submit_wrist(frame)
            if self.recorder is not None:
                self.recorder.record_camera(frame)

        def external_callback(frame):
            if self.camera_preview is not None:
                self.camera_preview.submit_external(frame)
            if self.recorder is not None:
                self.recorder.record_external_camera(frame)

        self.camera_stream = D435iStream(wrist_callback, enable_imu=False)
        self.camera_stream.start()
        self.external_camera_stream = ExternalCameraStream(external_callback,
                                                           device=external_camera)
        self.external_camera_stream.start()

    def start_camera_preview(self, external_camera):
        """Show both real camera feeds without creating a recording session."""
        if not self.backend.is_real:
            raise ValueError("--camera-preview requires --target real or mirror")
        self._start_camera_streams(external_camera, preview=True)

    def prepare_recording(self, output_root, task, external_camera=None,
                          preview=False):
        """Open cameras for recording, without creating a session yet.

        The operator still has to align GELLO and explicitly engage teleop.
        Until that succeeds camera callbacks only feed the optional preview,
        so an abandoned or refused attempt leaves no empty session directory.
        """
        if not self.backend.is_real:
            raise ValueError("--record-dir requires --target real or mirror")
        if self._recording_prepared or self.recorder is not None:
            raise RuntimeError("recording is already prepared or active")
        self._recording_task = validate_task_name(task)
        self._recording_output_root = str(Path(output_root) / self._recording_task)
        try:
            self._start_camera_streams(external_camera, preview=preview)
        except Exception:
            self.stop_recording()
            raise
        self._recording_prepared = True
        print("[Record] Cameras ready. Align GELLO, then press SPACE/ENTER "
              "to begin saving a session.")

    def start_recording(self):
        """Create the session after a successful manual engagement request."""
        if not self._recording_prepared:
            raise RuntimeError("recording was not prepared")
        if self.camera_stream is None or self.external_camera_stream is None:
            raise RuntimeError("recording cameras are not running")
        from data_collection import SessionRecorder
        from data_collection.recorder import HardwareStateSampler

        robot = self.backend.robot
        gripper = self.backend.gripper
        metadata = {
            "robot_ip": getattr(robot, "ip", None),
            "robot_model": getattr(robot, "robot_model", None),
            "robot_serial": getattr(robot, "serial_number", None),
            "control_frequency_hz": self.real_config.CONTROL_FREQUENCY,
            "joint_convention": "sim convention used by gello_teleop / RTDE wrapper",
            "gripper_present": gripper is not None,
            "task": self._recording_task,
        }
        self.recorder = SessionRecorder(self._recording_output_root,
                                        target=self.backend.name)
        self.recorder.start(metadata)
        try:
            calibration = self.camera_stream._calibration
            # Persist calibration returned after opening the actual device;
            # it is the authoritative depth scale for this session.
            with (self.recorder.path / "camera_calibration.json").open("w", encoding="utf-8") as f:
                import json
                json.dump(calibration, f, indent=2)
            external_metadata = self.external_camera_stream.metadata
            with (self.recorder.path / "external_camera.json").open("w", encoding="utf-8") as f:
                import json
                json.dump(external_metadata, f, indent=2)
            self.state_sampler = HardwareStateSampler(robot, gripper)
            self.state_sampler.start()
        except Exception:
            self.stop_recording()
            raise
        self._recording_prepared = False
        print(f"[Record] Session started: {self.recorder.path}")

    def _record_tick(self, phase, gello_angles, requested_q, gripper_ctrl, engaged):
        if getattr(self, "recorder", None) is None:
            return
        robot_state, gripper_state = (None, None)
        if self.state_sampler is not None:
            robot_state, gripper_state = self.state_sampler.snapshot()
        self.recorder.record_tick(phase, gello_angles, requested_q,
                                  gripper_ctrl, robot_state, gripper_state,
                                  engaged)

    def stop_recording(self):
        self._recording_prepared = False
        self._recording_output_root = None
        self._recording_task = None
        if getattr(self, "camera_preview", None) is not None:
            self.camera_preview.stop()
            self.camera_preview = None
        if getattr(self, "external_camera_stream", None) is not None:
            self.external_camera_stream.stop()
            self.external_camera_stream = None
        if getattr(self, "camera_stream", None) is not None:
            self.camera_stream.stop()
            self.camera_stream = None
        if getattr(self, "state_sampler", None) is not None:
            self.state_sampler.stop()
            self.state_sampler = None
        if getattr(self, "recorder", None) is not None:
            self.recorder.close()
            self.recorder = None

    # ── Kinematics helpers (used by the real backends) ────────────

    def physics_step(self):
        """Advance the simulation one step. Called by SimBackend."""
        mujoco.mj_step(self.model, self.data)

    def tcp_height_for_joints(self, q):
        """TCP height above the robot base, for a candidate joint vector.

        The safety filter's floor veto calls this before every servoJ. It
        runs on a scratch MjData with mj_kinematics (position only, no
        dynamics), so it is cheap enough for the 100 Hz control loop and
        cannot perturb the rendered simulation.

        Returns metres in the robot base frame — the same frame RTDE's
        getActualTCPPose() reports, so the threshold means the same thing
        in sim and on hardware.
        """
        self._fk_data.qpos[self.joint_qpos_ids] = q
        mujoco.mj_kinematics(self.model, self._fk_data)

        tcp_world = self._fk_data.site_xpos[self._tcp_site_id]
        base_pos = self._fk_data.xpos[self._base_id]
        base_rot = self._fk_data.xmat[self._base_id].reshape(3, 3)
        # The full transform, not a subtraction: the scene's base body carries
        # a 180° turn about world Z (menagerie's `base` is the URDF `base`
        # frame, while RTDE reports in `base_link`).
        #
        # For the height alone that extra turn cancels — Rz(180°) leaves z
        # untouched — so this agrees with getActualTCPPose()[2] either way.
        # Do not "simplify" it to a subtraction: base_pos still matters, and
        # any future caller wanting x or y needs the rotation to be right.
        # See check_hardware.py check [4] for the x/y version.
        return float((base_rot.T @ (tcp_world - base_pos))[2])

    def attach_viewer(self, viewer):
        """Give the sim backend the viewer once launch_passive has it."""
        self.viewer = viewer

    # ── Connect ──────────────────────────────────────────────────

    def connect_gello(self):
        """Connect to physical GELLO arm."""
        try:
            self.gello.connect()
            ids = self.gello.scan_bus()
            print(f"[GELLO] Motors on bus: {ids}")

            self.gello.torque_disable()
            if OPERATING_MODE:
                self.gello.set_operating_mode(OPERATING_MODE)

            self.gello_connected = True
            print("[GELLO] Ready!")
        except Exception as e:
            print(f"[GELLO] Connection failed: {e}")
            if self.backend.is_real:
                # Without a leader arm there is nothing to follow, and
                # "simulation-only mode" would be a lie while a real robot
                # is connected. Refuse rather than half-start.
                raise RuntimeError(
                    "GELLO is required for real-hardware teleop. "
                    "Run 'python -m teleop.real.check_hardware' to diagnose."
                ) from e
            print("[GELLO] Running in simulation-only mode")

    def connect_backend(self):
        """Connect whatever the target is. Raises if real hardware is not ready."""
        self.backend.connect()

    # ── Mapping ──────────────────────────────────────────────────

    def map_raw(self, gello_angles):
        """GELLO angles → UR5e angles, no unwrapping or smoothing.

        Used for the engagement comparison, which must judge the raw
        mapping rather than the filtered history.
        """
        raw = np.zeros(6)
        for ur5e_i, gello_i in enumerate(GELLO_TO_UR5E_MAP):
            if gello_i < len(gello_angles):
                raw[ur5e_i] = (gello_angles[gello_i] * JOINT_SCALES[ur5e_i]
                               + JOINT_OFFSETS[ur5e_i])
        return raw

    def map_joints(self, gello_angles):
        """GELLO joint angles → UR5e target qpos.

        Unwraps each joint relative to the previous target so the
        UR5e always takes the shortest angular path — prevents
        360° wrap-around rotations.
        """
        if gello_angles is None:
            return None

        raw = self.map_raw(gello_angles)

        if self.prev_angles is not None:
            # Unwrap each joint to shortest path from previous
            unwrapped = np.zeros(6)
            for i in range(6):
                diff = raw[i] - self.prev_angles[i]
                unwrapped[i] = self.prev_angles[i] + np.arctan2(np.sin(diff), np.cos(diff))
            # Exponential smoothing
            targets = SMOOTH_ALPHA * self.prev_angles + (1 - SMOOTH_ALPHA) * unwrapped
        else:
            targets = raw.copy()

        self.prev_angles = targets.copy()
        return targets

    def gripper_ctrl_from_j6(self, gello_angles):
        """GELLO J6 (motor 7) angle → gripper ctrl, 0=open 255=closed.

        Returns None when there is no J6 reading, so the caller can fall
        back to the keyboard toggle.
        """
        if gello_angles is None or len(gello_angles) <= 6:
            return None
        j6_deg = np.degrees(gello_angles[6])
        span = GRIPPER_J6_OPEN_DEG - GRIPPER_J6_CLOSED_DEG
        raw = (GRIPPER_J6_OPEN_DEG - j6_deg) / span * 255.0
        return float(np.clip(raw, 0.0, 255.0))

    # ── Engagement rules ─────────────────────────────────────────

    def engage_params(self):
        """(threshold rad, ramp seconds, auto-engage allowed).

        Real hardware is stricter on all three: a tighter alignment window,
        a slower ramp, and no auto-engage — a physical arm must not start
        moving because the operator happened to hold GELLO near home.
        """
        if self.backend.is_real:
            return (self.real_config.REAL_ENGAGE_THRESHOLD,
                    self.real_config.REAL_ENGAGE_RAMP_TIME,
                    self.real_config.REAL_ENGAGE_AUTO)
        return ENGAGE_THRESHOLD, ENGAGE_RAMP_TIME, True

    def engage_reference(self):
        """The pose GELLO must be aligned with before engaging.

        In sim that is UR5E_HOME, which is where the simulated arm is held.
        On real hardware it is the robot's *measured* pose — the arm is
        wherever the operator left it, and aligning to a nominal home would
        command a jump from the real pose to the assumed one.
        """
        if self.backend.is_real:
            try:
                return self.backend.get_current_joints()
            except Exception:
                return None
        return UR5E_HOME

    # ── Main Loop ────────────────────────────────────────────────

    def run(self, auxiliary_key_handler=None, auxiliary_tick_handler=None,
            auxiliary_shutdown_handler=None):
        """Launch the viewer (if any) + teleop loop.

        Phases:
          0. WAITING  — arm held. Align GELLO, then engage (SPACE, or
                        automatically in sim once within threshold).
          1. RAMPING  — smooth cosine blend from the held pose → GELLO.
          2. TELEOP   — full GELLO tracking.

        ESC (or 'x' in headless mode) returns to WAITING at any time.
        """
        shutdown_complete = False

        def shutdown(engaged):
            nonlocal shutdown_complete
            if shutdown_complete:
                return
            shutdown_complete = True
            self._shutdown(engaged, auxiliary_shutdown_handler)

        try:
            # Reset the simulation to home. In real/mirror mode this only
            # sets the preview; the physical arm is never moved to home.
            self.data.qpos[self.joint_qpos_ids] = UR5E_HOME
            mujoco.mj_forward(self.model, self.data)

            threshold, ramp_time, auto_allowed = self.engage_params()

            # Mutable flags, set from the viewer thread or the input thread
            flags = {"engage": False, "disengage": False, "gripper": False,
                     "camera": False, "quit": False}

            def key_callback(keycode: int):
                nonlocal auxiliary_key_handler
                if keycode == 32:               # SPACE
                    flags["engage"] = True
                elif keycode in (256, 88, 120):  # ESC / X / x
                    flags["disengage"] = True
                elif keycode in (71, 103):      # G / g
                    flags["gripper"] = True
                elif keycode in (67, 99):       # C / c
                    flags["camera"] = True
                elif auxiliary_key_handler is not None:
                    try:
                        auxiliary_key_handler(keycode)
                    except Exception as exc:
                        print(f"\n[Teleop] Auxiliary key handler disabled: {exc}")
                        auxiliary_key_handler = None

            self._print_banner(threshold, ramp_time, auto_allowed)

            if self.headless:
                self._start_stdin_thread(flags)
                self._loop(flags, threshold, ramp_time, auto_allowed,
                           auxiliary_tick_handler, shutdown)
            else:
                with mujoco.viewer.launch_passive(
                    self.model, self.data,
                    show_left_ui=True, show_right_ui=True,
                    key_callback=key_callback,
                ) as viewer:
                    self.attach_viewer(viewer)
                    self.backend.attach_viewer(viewer)
                    viewer.sync()
                    self._loop(flags, threshold, ramp_time, auto_allowed,
                               auxiliary_tick_handler, shutdown)
        finally:
            shutdown(False)

    def _print_banner(self, threshold, ramp_time, auto_allowed):
        print("\n" + "=" * 60)
        print(f"  GELLO → UR5e Teleop  |  target = {self.backend.name}")
        print("=" * 60)
        if self.headless:
            print("  [Enter] engage    x+[Enter] disengage    "
                  "q+[Enter] quit")
        else:
            print("  [SPACE] engage    [ESC] disengage")
            print("  [G] gripper       [C] D435i camera       Ctrl+C quit")
        print(f"  align window: {np.degrees(threshold):.0f}°   "
              f"ramp: {ramp_time:.1f}s   "
              f"auto-engage: {'yes' if auto_allowed else 'NO (manual only)'}")
        if self.backend.is_real:
            print("  Real hardware: keep the e-stop within reach.")
            print(f"  Limits: {np.degrees(self.real_config.MAX_JOINT_VELOCITY):.0f}°/s, "
                  f"{np.degrees(self.real_config.MAX_JOINT_ACCELERATION):.0f}°/s², "
                  f"joint margin {np.degrees(self.real_config.JOINT_LIMIT_MARGIN):.0f}°, "
                  f"TCP floor {self.real_config.MIN_TCP_HEIGHT * 100:.0f}cm")
        elif self.gello_connected:
            print("  Move GELLO near home → auto-engage")
        print("=" * 60)

    def _start_stdin_thread(self, flags):
        """Headless control: a daemon thread reading lines from stdin."""
        def reader():
            for line in sys.stdin:
                cmd = line.strip().lower()
                if cmd in ("q", "quit", "exit"):
                    flags["quit"] = True
                    return
                elif cmd in ("x", "stop"):
                    flags["disengage"] = True
                elif cmd in ("", "e", "engage"):
                    flags["engage"] = True

        threading.Thread(target=reader, daemon=True).start()

    def _loop(self, flags, threshold, ramp_time, auto_allowed,
              auxiliary_tick_handler=None, shutdown_handler=None):
        engaged = False
        if not self.backend.is_real and not self.gello_connected:
            engaged = True          # sim with no hardware: nothing to wait for
        engage_start = None         # ramp start timestamp
        ramp_start_ctrl = None      # pose at the engagement moment
        last_status_time = 0.0
        self._overruns = 0
        self._worst_period = 0.0

        # Last thing before the first iteration. On real hardware this arms
        # the RTDE watchdog, whose starvation action is to shut the control
        # script down — so it must not be armed during connect(), with GELLO
        # setup and the viewer launch still to come. See UR5eRTDE.arm_watchdog.
        self.backend.start_loop()

        # Real hardware wants a fixed 100 Hz; the sim loop keeps its 60 Hz.
        period = (self.real_config.CONTROL_DT if self.backend.is_real
                  else 0.015)

        try:
            while self.backend.is_running() and not flags["quit"]:
                t0 = time.time()
                requested_q = None
                phase = "waiting"

                gello_angles = None
                if self.gello_connected:
                    gello_angles = self.gello.read_joint_angles()

                gripper_ctrl = self.gripper_ctrl_from_j6(gello_angles)
                if gripper_ctrl is None:
                    gripper_ctrl = 255.0 if self.gripper_closed else 0.0

                # ── Disengage (ESC / 'x') ──────────────────
                if flags["disengage"]:
                    flags["disengage"] = False
                    flags["engage"] = False
                    if engaged:
                        engaged = False
                        engage_start = None
                        self.backend.disengage()
                        print(f"\n[Teleop] DISENGAGED. "
                              f"{self.backend.status_line()}")
                        print("  Realign GELLO, then engage again.")

                # ── Engagement check (phase 0 → 1) ────────
                if not engaged and gello_angles is not None:
                    reference = self.engage_reference()
                    if reference is None:
                        print("\r[Waiting] cannot read the robot pose",
                              end="", flush=True)
                    else:
                        mapped = self.map_raw(gello_angles)
                        diffs = np.arctan2(np.sin(mapped - reference),
                                           np.cos(mapped - reference))
                        diffs_deg = np.degrees(diffs)
                        max_diff = float(np.max(np.abs(diffs_deg)))

                        now = time.time()
                        if now - last_status_time > ENGAGE_STATUS_INTERVAL:
                            last_status_time = now
                            labels = "  ".join(
                                f"J{i}:{d:+.1f}°"
                                for i, d in enumerate(diffs_deg))
                            print(f"\r[Waiting] UR5e←GELLO err: {labels}"
                                  f"  |  max={max_diff:.1f}°"
                                  f" (threshold={np.degrees(threshold):.0f}°)",
                                  end="", flush=True)

                        aligned = max_diff < np.degrees(threshold)
                        auto = aligned and auto_allowed
                        manual = flags["engage"]

                        if manual and not aligned:
                            # Refusing here is the whole point on real
                            # hardware: engaging misaligned would command a
                            # step the filter must then spend seconds
                            # rate-limiting through.
                            flags["engage"] = False
                            print(f"\n[Teleop] REFUSED — GELLO is "
                                  f"{max_diff:.1f}° off, limit is "
                                  f"{np.degrees(threshold):.0f}°. "
                                  f"Align it first.")

                        if auto or (manual and aligned):
                            flags["engage"] = False
                            recording_ready = True
                            if getattr(self, "_recording_prepared", False):
                                try:
                                    # A session must exist before any real
                                    # arm motion is armed. If storage or a
                                    # camera fails here, remain in WAITING.
                                    self.start_recording()
                                except Exception as exc:
                                    recording_ready = False
                                    print("\n[Record] Cannot begin session; "
                                          f"teleop remains disengaged: {exc}")
                            if recording_ready:
                                engaged = True
                                engage_start = time.time()
                                ramp_start_ctrl = np.asarray(reference,
                                                             dtype=np.float64).copy()
                                # Reset smoothing so the first map_joints call
                                # starts from where the arm actually is.
                                self.prev_angles = ramp_start_ctrl.copy()
                                self.backend.engage(ramp_start_ctrl)
                                tag = "auto-aligned" if auto else "manual"
                                print(f"\n[Teleop] ENGAGED ({tag})!"
                                      f" Ramping {ramp_time:.1f}s...")
                                print("=" * 60)
                elif not engaged:
                    # No GELLO reading this frame. Swallowing the engage
                    # request silently here is indistinguishable on screen
                    # from the operator never pressing the key, so say so.
                    if flags["engage"]:
                        print("\n[Teleop] REFUSED — no GELLO reading. "
                              "Check the leader arm connection.")
                    flags["engage"] = False
                    if not self.gello_connected:
                        now = time.time()
                        if now - last_status_time > ENGAGE_STATUS_INTERVAL:
                            last_status_time = now
                            print("\r[Waiting] GELLO not connected — "
                                  "cannot engage", end="", flush=True)

                # ── Camera toggle (C key) ────────────────
                if flags["camera"]:
                    flags["camera"] = False
                    self._toggle_camera()

                # ── Gripper toggle (G key) ──────────────
                if flags["gripper"]:
                    flags["gripper"] = False
                    if self.gripper_ctrl_from_j6(gello_angles) is None:
                        self.gripper_closed = not self.gripper_closed
                        gripper_ctrl = 255.0 if self.gripper_closed else 0.0
                        state = ("CLOSED (ctrl=255)" if self.gripper_closed
                                 else "OPEN (ctrl=0)")
                        print(f"\n[Gripper] {state}")
                    else:
                        print(f"\n[Gripper] GELLO J6 is in control "
                              f"(ctrl={gripper_ctrl:.0f}) — "
                              f"squeeze the trigger instead")

                # ── Apply control ─────────────────────────
                if engaged and gello_angles is not None:
                    targets = self.map_joints(gello_angles)
                    requested_q = targets
                    phase = "teleop"

                    if engage_start is not None and targets is not None:
                        phase = "ramping"
                        elapsed = time.time() - engage_start
                        if elapsed < ramp_time:
                            # Cosine ease-in-out
                            t = elapsed / ramp_time
                            alpha = 0.5 - 0.5 * np.cos(np.pi * t)
                            targets = (ramp_start_ctrl
                                       + alpha * (targets - ramp_start_ctrl))
                        else:
                            engage_start = None
                            print("[Teleop] Ramp complete — full teleop.")

                    ok, msg = self.backend.step(targets, gripper_ctrl)
                    if not ok:
                        # The backend asked to stop: a rejected input
                        # stream, a protective stop, a lost connection.
                        engaged = False
                        engage_start = None
                        self.backend.disengage()
                        print(f"\n[Teleop] AUTO-DISENGAGED: {msg}")
                        print("  Realign GELLO, then engage again.")
                elif engaged:
                    phase = "teleop_input_missing"
                    # Engaged but this frame's GELLO read failed. Hold, and
                    # let the filter's staleness timer decide when a dropout
                    # becomes a disengage.
                    ok, msg = self.backend.step(None, gripper_ctrl)
                    if not ok:
                        engaged = False
                        engage_start = None
                        self.backend.disengage()
                        print(f"\n[Teleop] AUTO-DISENGAGED: {msg}")
                else:
                    # WAITING. In sim this re-asserts the home ctrl every
                    # frame (MuJoCo position actuators sag otherwise); on
                    # real hardware the backend sends nothing at all.
                    self.backend.hold(UR5E_HOME, gripper_ctrl)

                self._record_tick(phase, gello_angles, requested_q,
                                  gripper_ctrl, engaged)

                self.backend.sync_view()

                if auxiliary_tick_handler is not None:
                    try:
                        auxiliary_tick_handler({
                            "phase": phase,
                            "gello_angles": gello_angles,
                            "requested_q": requested_q,
                            "gripper_ctrl": gripper_ctrl,
                            "engaged": engaged,
                        })
                    except Exception as exc:
                        print(f"\n[Teleop] Auxiliary tick handler disabled: {exc}")
                        auxiliary_tick_handler = None

                dt = time.time() - t0
                # The RTDE watchdog shuts the control script down when input
                # is late, so a loop that overruns its period is a hard
                # failure, not a performance note. Report the worst overrun
                # once rather than every frame.
                if self.backend.is_real and dt > period * 1.5:
                    self._overruns += 1
                    if dt > self._worst_period:
                        self._worst_period = dt
                    if self._overruns == 1:
                        print(f"\n[Teleop] Loop overran its {period * 1000:.0f}ms "
                              f"period: {dt * 1000:.0f}ms. The RTDE watchdog "
                              f"tolerates "
                              f"{1000.0 / self.real_config.WATCHDOG_MIN_FREQUENCY:.0f}ms.")
                if dt < period:
                    time.sleep(period - dt)

        except KeyboardInterrupt:
            print("\n[Teleop] Interrupted.")
        finally:
            if shutdown_handler is None:
                self._shutdown(engaged)
            else:
                shutdown_handler(engaged)

    def _toggle_camera(self):
        if self.viewer is None:
            return
        if self.viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FIXED:
            self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            print("\n[Camera] Free view")
        else:
            self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self.viewer.cam.fixedcamid = self.d435i_camera_id
            print("\n[Camera] D435i RGB-D view")

    def _shutdown(self, engaged, auxiliary_shutdown_handler=None):
        """Every exit path stops the robot, then releases both buses."""
        try:
            if engaged:
                self.backend.disengage()
        except Exception as exc:
            print(f"[Teleop] Disengage during shutdown failed: {exc}")
        try:
            self.stop_recording()
        except Exception as exc:
            print(f"[Record] Shutdown failed: {exc}")
        if auxiliary_shutdown_handler is not None:
            try:
                auxiliary_shutdown_handler()
            except Exception as exc:
                print(f"[Teleop] Auxiliary shutdown handler failed: {exc}")
        status = ""
        try:
            status = self.backend.status_line()
        except Exception:
            pass
        try:
            self.backend.close()
        except Exception as exc:
            print(f"[Teleop] Backend close failed: {exc}")
        if self.gello_connected:
            try:
                self.gello.disconnect()
            except Exception as exc:
                print(f"[GELLO] Disconnect failed: {exc}")
        if status:
            print(f"[Teleop] {status}")
        # frames=0 means the filter was never called, i.e. the session never
        # left WAITING. That is a different failure from "engaged but the
        # arm did not move", and the stats alone do not distinguish them.
        if getattr(self, "_overruns", 0):
            print(f"[Teleop] Loop overran {self._overruns} times, "
                  f"worst {self._worst_period * 1000:.0f}ms.")
        if "frames=0 " in status:
            print("[Teleop] Never engaged — no command was ever sent to "
                  "the arm.")
            print("  The gripper still follows GELLO J6 while waiting, so a "
                  "moving gripper does not mean teleop was active.")
            print("  To engage: align GELLO to the arm's pose, then press "
                  "SPACE in the MuJoCo window (it must have focus).")
        print("[Teleop] Done.")


# ── Entry Point ────────────────────────────────────────────────────

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="GELLO → UR5e teleoperation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Run 'python -m teleop.real.check_hardware' before any "
               "real-hardware session.",
    )
    parser.add_argument(
        "--target", choices=["sim", "real", "mirror"], default="sim",
        help="sim: MuJoCo only (default). real: physical UR5e, no window. "
             "mirror: physical UR5e with a MuJoCo preview (recommended for "
             "hardware).")
    parser.add_argument(
        "--robot-ip", default=None,
        help="UR5e address (default from teleop/real/config.py, "
             "overridable with the UR5E_IP environment variable)")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Run the full real-hardware chain — connect, read state, "
             "filter every target — but never send a motion command.")
    parser.add_argument(
        "--no-gripper", action="store_true",
        help="Skip the DH AG-100 gripper (arm only).")
    parser.add_argument(
        "--record-dir", default=None,
        help="Record raw D435i RGB-D, GELLO, UR5e and gripper feedback into "
             "this directory (real/mirror only).")
    parser.add_argument(
        "--task", type=task_name_arg, default=None,
        help="Required with --record-dir; lowercase English task name using "
             "letters, digits, and underscores (for example pick_banana).")
    parser.add_argument(
        "--external-camera", default=None,
        help="Stable V4L2 path for the fixed external RGB camera. Defaults "
             "to the surveyed LRCP P1080P by-id path when recording.")
    parser.add_argument(
        "--camera-preview", action="store_true",
        help="Show wrist D435i RGB and fixed external RGB in a separate "
             "non-blocking OpenCV window during real/mirror teleop.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.record_dir and args.task is None:
        print("[Record] --task is required with --record-dir")
        return 2

    teleop = GelloTeleop(
        target=args.target,
        robot_ip=args.robot_ip,
        dry_run=args.dry_run,
        use_gripper=not args.no_gripper,
    )

    if args.target != "sim":
        # Connect the robot before GELLO: if the robot is not ready we want
        # to fail before touching the leader arm, and the error message from
        # UR5eRTDE carries the remedy.
        try:
            teleop.connect_backend()
        except Exception as exc:
            print(f"\n[Robot] {exc}")
            print("[Robot] Run 'python -m teleop.real.check_hardware' "
                  "for a full diagnosis.")
            return 1
        if args.dry_run:
            print("[Robot] DRY RUN — no motion commands will be sent.")
    else:
        teleop.connect_backend()

    try:
        teleop.connect_gello()
    except RuntimeError as exc:
        print(f"\n[GELLO] {exc}")
        teleop.backend.close()
        return 1

    if args.record_dir:
        try:
            if args.external_camera is None:
                try:
                    from data_collection.external_camera import DEFAULT_EXTERNAL_CAMERA
                except ImportError:
                    DEFAULT_EXTERNAL_CAMERA = None
                args.external_camera = DEFAULT_EXTERNAL_CAMERA
            teleop.prepare_recording(args.record_dir, args.task,
                                     args.external_camera,
                                     preview=args.camera_preview)
        except Exception as exc:
            print(f"\n[Record] Cannot prepare data capture: {exc}")
            teleop.stop_recording()
            teleop.backend.close()
            if teleop.gello_connected:
                teleop.gello.disconnect()
            return 1
    elif args.camera_preview:
        try:
            from data_collection.external_camera import DEFAULT_EXTERNAL_CAMERA
            teleop.start_camera_preview(args.external_camera or DEFAULT_EXTERNAL_CAMERA)
        except Exception as exc:
            print(f"\n[Camera preview] Cannot start: {exc}")
            teleop.backend.close()
            if teleop.gello_connected:
                teleop.gello.disconnect()
            return 1

    teleop.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
