"""
GELLO → MuJoCo UR5e Pick-and-Place Teleoperation

Desktop pick-and-place scene:
  - Large table (0.85m × 0.6m) at desk height, UR5e mounted on table
  - Target bin + 4 graspable objects (bottle, lemon, milk, bread)
  - Object reset, EE teleport, status display, auto-grasp mode

Usage:
    python pick_place_teleop.py

Controls:
    [SPACE]  Force-engage teleop
    [G]      Toggle gripper open / close
    [C]      Cycle cameras (free / D435i / overview)
    [R]      Randomize all object positions on table
    [1-4]    Select active object
    [T]      Teleport active object to EE pinch site
    [P]      Print EE and object positions
    [B]      Toggle auto-grasp mode
    [H]      Reset UR5e to home pose
    Ctrl+C   Quit
"""

import time
import numpy as np
import mujoco
import mujoco.viewer

try:
    try:
        from gello_driver import GelloArm, OPERATING_MODE
    except ImportError:
        from teleop.gello_driver import GelloArm, OPERATING_MODE
    _HAS_GELLO = True
except ImportError:
    _HAS_GELLO = False
    GelloArm = None
    OPERATING_MODE = None
    print("[Warning] dynamixel_sdk not available — GELLO hardware disabled")

# ── Paths ──────────────────────────────────────────────────────────
SCENE_XML = "scenes/scene_desktop_pick_place.xml"

# ── Joint mapping ──────────────────────────────────────────────────
GELLO_TO_UR5E_MAP = [0, 1, 2, 3, 4, 5]
JOINT_SCALES = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

import math as _math
JOINT_OFFSETS = [
    -_math.pi,           # J0
     0.0,                # J1
    -_math.pi,           # J2
    -_math.pi / 2,       # J3
    -_math.pi,           # J4
    -_math.pi / 2,       # J5
]

# UR5e home pose (original, matches GELLO calibration)
UR5E_HOME = np.array([-_math.pi/2, -_math.pi/2, -_math.pi/2, -_math.pi/2, _math.pi/2, 0.0])

# Smoothing
SMOOTH_ALPHA = 0.03
ENGAGE_THRESHOLD = 0.30
ENGAGE_RAMP_TIME = 1.0
ENGAGE_STATUS_INTERVAL = 0.5

# ── Table & scene config ───────────────────────────────────────────
TABLE_Z = 0.60          # table surface z (UR5e base sits on this)

# Object config (2 cylindrical objects)
OBJECT_NAMES = ["bottle", "cup"]

# 1.275m × 0.9m table: x in [-0.6375, 0.6375], y in [-0.9, 0.0]
# UR5e at [0,0,TABLE_Z] is at center of back edge (y=0), arm reaches -Y over table
SPAWN_X_RANGE = (-0.50, 0.50)
SPAWN_Y_RANGE = (-0.75, -0.15)
SPAWN_Z = TABLE_Z + 0.07   # mesh bottom clearance above table

# Bin bounds (for success detection)
BIN_CENTER = np.array([0.35, -0.70, TABLE_Z + 0.044])
BIN_HALF_SIZE = np.array([0.10, 0.08, 0.025])

# Auto-grasp distance threshold (m)
AUTO_GRASP_DIST = 0.04


class PickPlaceTeleop:
    """GELLO-to-MuJoCo pick-and-place teleoperation loop."""

    def __init__(self, scene_xml=SCENE_XML):
        # Load model
        self.model = mujoco.MjModel.from_xml_path(scene_xml)
        self.data = mujoco.MjData(self.model)

        # ── Move UR5e base onto table ──────────────────────────
        base_id = self.model.body("base").id
        self.model.body_pos[base_id] = [0.0, 0.0, TABLE_Z]

        # UR5e joints
        self.joint_names = [
            "shoulder_pan_joint", "shoulder_lift_joint",
            "elbow_joint", "wrist_1_joint",
            "wrist_2_joint", "wrist_3_joint",
        ]
        self.joint_qpos_ids = [
            self.model.joint(name).qposadr[0] for name in self.joint_names
        ]

        # UR5e actuators
        self.actuator_names = [
            "shoulder_pan", "shoulder_lift", "elbow",
            "wrist_1", "wrist_2", "wrist_3",
        ]
        self.actuator_ids = [
            self.model.actuator(name).id for name in self.actuator_names
        ]

        # Re-parent gripper to UR5e wrist_3_link
        w3_id = self.model.body("wrist_3_link").id
        gm_id = self.model.body("gripper_base_mount").id
        self.model.body_parentid[gm_id] = w3_id
        self.model.body_pos[gm_id] = [0.0, 0.1, 0.0]
        self.model.body_quat[gm_id] = [-1.0, 1.0, 0.0, 0.0]

        # Re-parent D435i to wrist_3_link
        cam_id = self.model.body("d435i").id
        self.model.body_parentid[cam_id] = w3_id
        self.model.body_pos[cam_id] = [0.0, 0.13, 0.1]
        self.model.body_quat[cam_id] = [0.0, 0.0, 0.707107, 0.707107]

        # Gripper actuator
        self.gripper_actuator_id = self.model.actuator("gripper_fingers").id

        # D435i camera + scene overview camera
        self.d435i_camera_id = self.model.camera("d435i_rgb_camera").id
        self.overview_camera_id = self.model.camera("scene_overview").id

        # ── Object tracking ────────────────────────────────────
        self.object_joints = {}
        for name in OBJECT_NAMES:
            jid = self.model.joint(f"{name}_free").id
            self.object_joints[name] = {
                "joint_id": jid,
                "qpos_addr": self.model.jnt_qposadr[jid],
                "qvel_addr": self.model.jnt_dofadr[jid],
            }

        # Store initial object positions from XML body pos attributes
        for name in OBJECT_NAMES:
            addr = self.object_joints[name]["qpos_addr"]
            body_pos = self.model.body(name).pos.copy()
            self.data.qpos[addr:addr+3] = body_pos
            self.data.qpos[addr+3:addr+7] = [1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)
        self.initial_object_qpos = {}
        for name in OBJECT_NAMES:
            addr = self.object_joints[name]["qpos_addr"]
            self.initial_object_qpos[name] = self.data.qpos[addr:addr+7].copy()

        print(f"[MuJoCo] {self.model.nbody} bodies, {self.model.njnt} joints, "
              f"{len(OBJECT_NAMES)} objects on table")
        print(f"[MuJoCo] UR5e base at z={TABLE_Z:.2f}m, table surface at z={TABLE_Z:.2f}m")

        # GELLO driver
        self.gello = GelloArm() if _HAS_GELLO else None
        self.gello_connected = False

        # State
        self.prev_angles = None
        self.gripper_closed = False
        self.active_object_idx = 0

    # ── Connect ──────────────────────────────────────────────────

    def connect_gello(self):
        """Connect to physical GELLO arm."""
        if not _HAS_GELLO:
            print("[GELLO] dynamixel_sdk not installed — simulation-only mode")
            return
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

    # ── Joint Mapping ────────────────────────────────────────────

    def map_joints(self, gello_angles):
        """GELLO joint angles → UR5e target qpos."""
        if gello_angles is None:
            return None

        raw = np.zeros(6)
        for ur5e_i, gello_i in enumerate(GELLO_TO_UR5E_MAP):
            if gello_i < len(gello_angles):
                a = gello_angles[gello_i] * JOINT_SCALES[ur5e_i] + JOINT_OFFSETS[ur5e_i]
                raw[ur5e_i] = a

        if self.prev_angles is not None:
            unwrapped = np.zeros(6)
            for i in range(6):
                diff = raw[i] - self.prev_angles[i]
                unwrapped[i] = self.prev_angles[i] + np.arctan2(np.sin(diff), np.cos(diff))
            targets = SMOOTH_ALPHA * self.prev_angles + (1 - SMOOTH_ALPHA) * unwrapped
        else:
            targets = raw.copy()

        self.prev_angles = targets.copy()
        return targets

    # ── Object Management ────────────────────────────────────────

    def randomize_objects(self):
        """Scatter all objects to random positions on the table."""
        for name in OBJECT_NAMES:
            x = np.random.uniform(*SPAWN_X_RANGE)
            y = np.random.uniform(*SPAWN_Y_RANGE)
            qpos_addr = self.object_joints[name]["qpos_addr"]
            self.data.qpos[qpos_addr:qpos_addr+3] = [x, y, SPAWN_Z]
            self.data.qpos[qpos_addr+3:qpos_addr+7] = [1, 0, 0, 0]
            qvel_addr = self.object_joints[name]["qvel_addr"]
            self.data.qvel[qvel_addr:qvel_addr+6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        print(f"[Objects] Randomized {len(OBJECT_NAMES)} objects on table")

    def reset_objects_to_initial(self):
        """Reset all objects to their initial positions."""
        for name in OBJECT_NAMES:
            addr = self.object_joints[name]["qpos_addr"]
            self.data.qpos[addr:addr+7] = self.initial_object_qpos[name]
            qvel_addr = self.object_joints[name]["qvel_addr"]
            self.data.qvel[qvel_addr:qvel_addr+6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        print(f"[Objects] Reset to initial positions")

    def teleport_object_to_ee(self, obj_name):
        """Teleport object to just below the gripper pinch site."""
        pinch_pos = self.data.site("gripper_pinch").xpos.copy()
        qpos_addr = self.object_joints[obj_name]["qpos_addr"]
        self.data.qpos[qpos_addr:qpos_addr+3] = pinch_pos + [0, 0, -0.04]
        self.data.qpos[qpos_addr+3:qpos_addr+7] = [1, 0, 0, 0]
        qvel_addr = self.object_joints[obj_name]["qvel_addr"]
        self.data.qvel[qvel_addr:qvel_addr+6] = 0.0

    def get_object_pos(self, obj_name):
        """Get world position of an object."""
        return self.data.body(obj_name).xpos.copy()

    def check_grasp_proximity(self):
        """Check if any object is near the gripper pinch site."""
        pinch_pos = self.data.site("gripper_pinch").xpos
        for name in OBJECT_NAMES:
            obj_pos = self.get_object_pos(name)
            dist = np.linalg.norm(pinch_pos - obj_pos)
            if dist < AUTO_GRASP_DIST:
                return True, name
        return False, None

    def check_in_bin(self, obj_name):
        """Check if object is inside the target bin."""
        obj_pos = self.get_object_pos(obj_name)
        delta = obj_pos - BIN_CENTER
        return np.all(np.abs(delta) < BIN_HALF_SIZE)

    def print_status(self):
        """Print current EE pose and object positions."""
        ee = self.data.body("wrist_3_link").xpos
        pinch = self.data.site("gripper_pinch").xpos
        state = "CLOSED" if self.gripper_closed else "OPEN"
        active = OBJECT_NAMES[self.active_object_idx]

        print(f"\n{'='*50}")
        print(f"  Gripper: {state}  |  Active Object: {active}")
        print(f"  EE position:  [{ee[0]:.3f}, {ee[1]:.3f}, {ee[2]:.3f}]")
        print(f"  Pinch site:   [{pinch[0]:.3f}, {pinch[1]:.3f}, {pinch[2]:.3f}]")
        print(f"  Objects:")
        for name in OBJECT_NAMES:
            pos = self.get_object_pos(name)
            in_bin = " ✓ IN BIN" if self.check_in_bin(name) else ""
            marker = " ← active" if name == active else ""
            print(f"    {name:12s}: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]{in_bin}{marker}")
        print(f"{'='*50}\n")

    # ── Main Loop ────────────────────────────────────────────────

    def run(self):
        """Launch MuJoCo viewer + pick-and-place teleop loop."""
        # Reset to home
        self.data.qpos[self.joint_qpos_ids] = UR5E_HOME
        mujoco.mj_forward(self.model, self.data)

        # Engagement state
        engaged = not self.gello_connected
        engage_start = None
        ramp_start_ctrl = None
        last_status_time = 0.0

        # Mutable flags set by keyboard callback (runs in viewer thread)
        force_engage = [False]
        gripper_toggle = [False]
        camera_toggle = [False]
        reset_objects = [False]
        teleport_object = [False]
        print_status_flag = [False]
        auto_grasp = [False]
        reset_arm = [False]
        active_object = [0]  # 0-3 for OBJECT_NAMES

        def key_callback(keycode: int):
            if keycode == 32:               # SPACE
                force_engage[0] = True
            elif keycode in (71, 103):      # G / g
                gripper_toggle[0] = True
            elif keycode in (67, 99):       # C / c
                camera_toggle[0] = True
            elif keycode in (82, 114):      # R / r
                reset_objects[0] = True
            elif keycode in (84, 116):      # T / t
                teleport_object[0] = True
            elif keycode in (80, 112):      # P / p
                print_status_flag[0] = True
            elif keycode in (66, 98):       # B / b
                auto_grasp[0] = not auto_grasp[0]
            elif keycode in (72, 104):      # H / h
                reset_arm[0] = True
            elif 49 <= keycode <= 50:       # 1-2
                active_object[0] = keycode - 49

        print("\n" + "=" * 55)
        print("  Pick-and-Place Teleop  |  Ctrl+C to quit")
        print("  [G] Toggle gripper     |  [C] Cycle camera (free/D435i/overview)")
        print("  [R] Randomize objects  |  [T] Teleport object to EE")
        print("  [1-2] Select object    |  [P] Print status")
        print("  [B] Auto-grasp toggle   |  [H] Reset arm to home")
        print("  [SPACE] Engage teleop")
        print("=" * 55)
        print(f"  Objects: {', '.join(OBJECT_NAMES)}")
        print(f"  Table: z={TABLE_Z:.2f}m, UR5e base on table")
        print(f"  Active: {OBJECT_NAMES[self.active_object_idx]}")
        print("=" * 55)

        d435i_view = [False]
        camera_mode = [0]  # 0=free, 1=D435i, 2=overview
        frame_count = 0

        with mujoco.viewer.launch_passive(
            self.model, self.data,
            show_left_ui=True, show_right_ui=True,
            key_callback=key_callback,
        ) as viewer:
            viewer.sync()

            try:
                while viewer.is_running():
                    t0 = time.time()
                    frame_count += 1

                    # ── Read GELLO ────────────────────────────
                    gello_angles = None
                    if self.gello_connected:
                        gello_angles = self.gello.read_joint_angles()

                    # ── Engagement check ───────────────────────
                    if not engaged and gello_angles is not None:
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

                        now = time.time()
                        if now - last_status_time > ENGAGE_STATUS_INTERVAL:
                            last_status_time = now
                            labels = "  ".join(
                                f"J{i}:{d:+.1f}°" for i, d in enumerate(diffs_deg)
                            )
                            print(f"\r[Waiting] err: {labels}"
                                  f"  |  max={max_diff:.1f}°"
                                  f" (thresh={np.degrees(ENGAGE_THRESHOLD):.0f}°)",
                                  end="", flush=True)

                        auto = max_diff < np.degrees(ENGAGE_THRESHOLD)
                        if auto or force_engage[0]:
                            engaged = True
                            engage_start = time.time()
                            ramp_start_ctrl = self.data.qpos[
                                self.joint_qpos_ids].copy()
                            self.prev_angles = ramp_start_ctrl.copy()
                            tag = "auto-aligned" if auto else "SPACE"
                            print(f"\n[Teleop] ENGAGED ({tag})!"
                                  f" Ramping {ENGAGE_RAMP_TIME:.1f}s...")
                            print("=" * 55)
                            force_engage[0] = False

                    # ── Update active object ──────────────────
                    self.active_object_idx = active_object[0]

                    # ── Object reset (R key) ──────────────────
                    if reset_objects[0]:
                        self.randomize_objects()
                        reset_objects[0] = False

                    # ── Teleport object to EE (T key) ─────────
                    if teleport_object[0]:
                        obj = OBJECT_NAMES[active_object[0]]
                        self.teleport_object_to_ee(obj)
                        print(f"\n[Object] '{obj}' teleported to EE pinch site")
                        teleport_object[0] = False

                    # ── Print status (P key) ──────────────────
                    if print_status_flag[0]:
                        self.print_status()
                        print_status_flag[0] = False

                    # ── Reset arm to home (H key) ─────────────
                    if reset_arm[0]:
                        self.data.qpos[self.joint_qpos_ids] = UR5E_HOME
                        self.prev_angles = UR5E_HOME.copy()
                        mujoco.mj_forward(self.model, self.data)
                        print("\n[Arm] Reset to home pose")
                        reset_arm[0] = False

                    # ── Gripper toggle (G key) ────────────────
                    if gripper_toggle[0]:
                        self.gripper_closed = not self.gripper_closed
                        state = "CLOSED (ctrl=255)" if self.gripper_closed else "OPEN (ctrl=0)"
                        print(f"\n[Gripper] {state}")
                        gripper_toggle[0] = False

                    # ── Camera toggle (C key) ─────────────────
                    if camera_toggle[0]:
                        camera_mode[0] = (camera_mode[0] + 1) % 3
                        if camera_mode[0] == 0:
                            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                            print("\n[Camera] Free view")
                        elif camera_mode[0] == 1:
                            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                            viewer.cam.fixedcamid = self.d435i_camera_id
                            print("\n[Camera] D435i RGB-D view")
                        else:  # camera_mode == 2
                            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                            viewer.cam.fixedcamid = self.overview_camera_id
                            print("\n[Camera] Scene overview (wide-angle)")
                        camera_toggle[0] = False

                    # ── Auto-grasp check ───────────────────────
                    if auto_grasp[0] and not self.gripper_closed and frame_count % 3 == 0:
                        near, obj_name = self.check_grasp_proximity()
                        if near:
                            self.gripper_closed = True
                            print(f"\n[Auto-Grasp] '{obj_name}' near pinch site → CLOSING")

                    # ── Apply control ──────────────────────────
                    if engaged and gello_angles is not None:
                        targets = self.map_joints(gello_angles)

                        if engage_start is not None and targets is not None:
                            elapsed = time.time() - engage_start
                            if elapsed < ENGAGE_RAMP_TIME:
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
                        for i, t in enumerate(UR5E_HOME):
                            self.data.ctrl[self.actuator_ids[i]] = t

                    # ── Gripper control ─────────────────────────
                    self.data.ctrl[self.gripper_actuator_id] = \
                        255.0 if self.gripper_closed else 0.0

                    # ── Step physics ────────────────────────────
                    mujoco.mj_step(self.model, self.data)

                    # ── Render ──────────────────────────────────
                    viewer.sync()

                    # ── Keep ~60 Hz ─────────────────────────────
                    dt = time.time() - t0
                    if dt < 0.015:
                        time.sleep(0.015 - dt)

            except KeyboardInterrupt:
                print("\n[Teleop] Stopped.")

        if self.gello_connected and self.gello is not None:
            self.gello.disconnect()
        print("[Teleop] Done.")


# ── Entry Point ────────────────────────────────────────────────────
if __name__ == "__main__":
    teleop = PickPlaceTeleop()
    teleop.connect_gello()
    teleop.run()
