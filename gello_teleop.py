"""
GELLO → MuJoCo UR5e Teleoperation

Reads joint angles from the physical GELLO arm (Dynamixel motors)
and drives a simulated UR5e in MuJoCo in real-time.

Usage:
    python gello_teleop.py

Controls:
    Move the physical GELLO arm → simulated UR5e follows
    [SPACE]  Force-engage teleop
    [G]      Toggle gripper open / close
    Ctrl+C   Quit
"""

import time
import numpy as np
import mujoco
import mujoco.viewer

from gello_driver import GelloArm, OPERATING_MODE

# ── Paths ──────────────────────────────────────────────────────────
SCENE_XML = "scene_ur5e_gripper.xml"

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
    -_math.pi,           # J0: UR5e -90° | GELLO ~96°  → offset -180°
     0.0,                # J1: UR5e -90° | GELLO ~-89° → offset    0°
    -_math.pi,           # J2: UR5e -90° | GELLO ~-84° dir=-1 → 84° → offset -180°
    -_math.pi / 2,       # J3: UR5e -90° | GELLO ~-3°  → offset  -90°
    -_math.pi,           # J4: UR5e  90° | GELLO (flipped) ~-88° → offset -180°
    -_math.pi / 2,       # J5: UR5e   0° | GELLO ~92°  → offset  -90°
]

# UR5e home pose — set to match GELLO zero position (radians)
# GELLO zero: [85.3, -94.4, 93.6, -2.9, -90.3, 88.6]° → mapped UR5e:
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


class GelloTeleop:
    """GELLO-to-MuJoCo teleoperation loop."""

    def __init__(self, scene_xml=SCENE_XML):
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

        # Re-parent gripper to UR5e wrist_3_link (avoids weld constraint issues)
        w3_id = self.model.body("wrist_3_link").id
        gm_id = self.model.body("gripper_base_mount").id
        self.model.body_parentid[gm_id] = w3_id
        # Mount at attachment_site: pos="0 0.1 0" quat="-1 1 0 0"
        self.model.body_pos[gm_id] = [0.0, 0.1, 0.0]
        self.model.body_quat[gm_id] = [-1.0, 1.0, 0.0, 0.0]

        # Gripper actuator (Robotiq 2F-85, ctrlrange 0=open 255=closed)
        self.gripper_actuator_id = self.model.actuator("gripper_fingers").id

        print(f"[MuJoCo] {self.model.njnt} joints, {self.model.nu} actuators "
              f"(UR5e ×6 + gripper ×1)")

        # GELLO driver
        self.gello = GelloArm()
        self.gello_connected = False

        # State
        self.prev_angles = None
        self.gripper_closed = False            # toggle state for G key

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
            print("[GELLO] Running in simulation-only mode")

    # ── Mapping ──────────────────────────────────────────────────

    def map_joints(self, gello_angles):
        """GELLO joint angles → UR5e target qpos.

        Unwraps each joint relative to the previous target so the
        UR5e always takes the shortest angular path — prevents
        360° wrap-around rotations.
        """
        if gello_angles is None:
            return None

        raw = np.zeros(6)
        for ur5e_i, gello_i in enumerate(GELLO_TO_UR5E_MAP):
            if gello_i < len(gello_angles):
                a = gello_angles[gello_i] * JOINT_SCALES[ur5e_i] + JOINT_OFFSETS[ur5e_i]
                raw[ur5e_i] = a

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

    # ── Main Loop ────────────────────────────────────────────────

    def run(self):
        """Launch MuJoCo viewer + teleop loop.

        Phases:
          0. WAITING  — UR5e locked at home. Move GELLO near home to
                        auto-engage, or press SPACE to force engage.
          1. RAMPING  — smooth cosine blend from home → GELLO (~1 s).
          2. TELEOP   — full GELLO tracking.
        """
        # Reset to home
        self.data.qpos[self.joint_qpos_ids] = UR5E_HOME
        mujoco.mj_forward(self.model, self.data)

        # Engagement state
        engaged = not self.gello_connected  # skip if no hardware
        engage_start = None                 # ramp start timestamp
        ramp_start_ctrl = None              # ctrl at engagement moment
        last_status_time = 0.0

        # Mutable flags set by keyboard callback (runs in viewer thread)
        force_engage = [False]
        gripper_toggle = [False]

        def key_callback(keycode: int):
            if keycode == 32:               # SPACE
                force_engage[0] = True
            elif keycode in (71, 103):      # G / g
                gripper_toggle[0] = True

        print("\n" + "=" * 55)
        print("  GELLO → UR5e Teleop  |  Ctrl+C to quit")
        print("  [G] Toggle gripper   |  [SPACE] Engage teleop")
        if self.gello_connected:
            print("  Move GELLO near home → auto-engage")
        print("=" * 55)

        with mujoco.viewer.launch_passive(
            self.model, self.data,
            show_left_ui=True, show_right_ui=True,
            key_callback=key_callback,
        ) as viewer:
            viewer.sync()

            try:
                while viewer.is_running():
                    t0 = time.time()

                    # ── Read GELLO ────────────────────────────
                    gello_angles = None
                    if self.gello_connected:
                        gello_angles = self.gello.read_joint_angles()

                    # ── Engagement check (phase 0 → 1) ────────
                    if not engaged and gello_angles is not None:
                        # Compare MAPPED UR5e angles against home
                        # (not GELLO raw — what matters is where the
                        #  UR5e would move to)
                        mapped = np.zeros(6)
                        for ur5e_i, gello_i in enumerate(GELLO_TO_UR5E_MAP):
                            if gello_i < len(gello_angles):
                                a = gello_angles[gello_i] * JOINT_SCALES[ur5e_i] \
                                    + JOINT_OFFSETS[ur5e_i]
                                mapped[ur5e_i] = a

                        diffs_deg = []
                        for i in range(6):
                            d = mapped[i] - UR5E_HOME[i]
                            d = np.arctan2(np.sin(d), np.cos(d))
                            diffs_deg.append(np.degrees(d))
                        max_diff = max(abs(d) for d in diffs_deg)

                        # Periodic status
                        now = time.time()
                        if now - last_status_time > ENGAGE_STATUS_INTERVAL:
                            last_status_time = now
                            labels = "  ".join(
                                f"J{i}:{d:+.1f}°" for i, d in enumerate(diffs_deg)
                            )
                            print(f"\r[Waiting] UR5e←GELLO err: {labels}"
                                  f"  |  max={max_diff:.1f}°"
                                  f" (threshold={np.degrees(ENGAGE_THRESHOLD):.0f}°)",
                                  end="", flush=True)

                        # Trigger: auto (close enough) or SPACE
                        auto = max_diff < np.degrees(ENGAGE_THRESHOLD)
                        if auto or force_engage[0]:
                            engaged = True
                            engage_start = time.time()
                            # Ramp from *current UR5e qpos*, not UR5E_HOME
                            ramp_start_ctrl = self.data.qpos[
                                self.joint_qpos_ids].copy()
                            # Reset smoothing so first map_joints is clean
                            self.prev_angles = ramp_start_ctrl.copy()
                            tag = "auto-aligned" if auto else "SPACE"
                            print(f"\n[Teleop] ENGAGED ({tag})!"
                                  f" Ramping {ENGAGE_RAMP_TIME:.1f}s...")
                            print("=" * 55)
                            force_engage[0] = False

                    # ── Gripper toggle (G key) ──────────────
                    if gripper_toggle[0]:
                        self.gripper_closed = not self.gripper_closed
                        state = "CLOSED (ctrl=255)" if self.gripper_closed else "OPEN (ctrl=0)"
                        print(f"\n[Gripper] {state}")
                        gripper_toggle[0] = False

                    # ── Apply control ─────────────────────────
                    if engaged:
                        targets = self.map_joints(gello_angles)

                        if engage_start is not None and targets is not None:
                            elapsed = time.time() - engage_start
                            if elapsed < ENGAGE_RAMP_TIME:
                                # Cosine ease-in-out
                                t = elapsed / ENGAGE_RAMP_TIME
                                alpha = 0.5 - 0.5 * np.cos(np.pi * t)
                                targets = (ramp_start_ctrl
                                           + alpha * (targets - ramp_start_ctrl))
                            else:
                                engage_start = None
                                print("[Teleop] Ramp complete — full teleop.")

                        if targets is not None:
                            for i, t in enumerate(targets):
                                self.data.ctrl[self.actuator_ids[i]] = t
                    else:
                        # ── WAITING: lock UR5e at home ────────
                        for i, t in enumerate(UR5E_HOME):
                            self.data.ctrl[self.actuator_ids[i]] = t

                    # ── Gripper control (always active) ───────
                    self.data.ctrl[self.gripper_actuator_id] = \
                        255.0 if self.gripper_closed else 0.0

                    # ── Step physics ──────────────────────────
                    mujoco.mj_step(self.model, self.data)

                    # ── Render ────────────────────────────────
                    viewer.sync()

                    # ── Keep ~60 Hz ───────────────────────────
                    dt = time.time() - t0
                    if dt < 0.015:
                        time.sleep(0.015 - dt)

            except KeyboardInterrupt:
                print("\n[Teleop] Stopped.")

        if self.gello_connected:
            self.gello.disconnect()
        print("[Teleop] Done.")


# ── Entry Point ────────────────────────────────────────────────────
if __name__ == "__main__":
    teleop = GelloTeleop()
    teleop.connect_gello()
    teleop.run()
