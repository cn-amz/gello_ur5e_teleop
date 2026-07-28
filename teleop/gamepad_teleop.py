"""
Gamepad → MuJoCo UR5e Cartesian Teleoperation

Reads a gamepad (Xbox / PS / standard HID) and drives a simulated UR5e
using Cartesian velocity control with DLS inverse kinematics.

Usage:
    python gamepad_teleop.py

Controls:
    Right Stick X/Y    End-effector linear velocity (tool frame X/Y)
    D-Pad Up/Down      End-effector linear velocity Z (tool frame)
    Left Stick X/Y     End-effector angular velocity (roll / pitch)
    L2 / R2 Triggers   End-effector angular velocity (yaw)
    [A]                Toggle teleop enable / disable
    [B]                Toggle gripper open / close
    [C]                Toggle D435i wrist camera / free view
    Ctrl+C             Quit
"""

import time
import os

# ── Work around broken NVIDIA GLX (driver version mismatch) ─────────
# If NVIDIA GLX fails with "BadValue", fall back to Mesa software rendering.
# Remove this block once NVIDIA driver is fixed (nvidia-smi should work).
if "MUJOCO_GL_SKIP_FALLBACK" not in os.environ:
    os.environ.setdefault("__GLX_VENDOR_LIBRARY_NAME", "mesa")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

import numpy as np
import mujoco
import mujoco.viewer

# ── Paths ──────────────────────────────────────────────────────────
SCENE_XML = "scenes/scene_ur5e_gripper.xml"

# ── Control parameters ─────────────────────────────────────────────
MAX_LINEAR_VEL  = 0.15   # m/s at full joystick deflection
MAX_ANGULAR_VEL = 0.8    # rad/s at full joystick deflection
MAX_JOINT_VEL   = 3.0    # rad/s per-joint velocity clamp (safety)
DEADZONE        = 0.12   # inner deadzone (fraction of full range)
DLS_DAMPING     = 0.05   # IK damping factor (higher = stabler, less precise)

# ── UR5e home pose ─────────────────────────────────────────────────
UR5E_HOME = np.array([-np.pi/2, -np.pi/2, -np.pi/2, -np.pi/2, np.pi/2, 0.0])


def apply_deadzone(value, threshold=DEADZONE):
    """Apply deadzone with linear rescaling so output starts from 0 at threshold."""
    if abs(value) < threshold:
        return 0.0
    sign = 1.0 if value > 0 else -1.0
    return sign * (abs(value) - threshold) / (1.0 - threshold)


class GamepadTeleop:
    """Gamepad-to-MuJoCo Cartesian teleoperation loop."""

    def __init__(self, scene_xml=SCENE_XML):
        # ── Load MuJoCo model ──────────────────────────────────────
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

        # UR5e dof addresses (for extracting Jacobian columns)
        self.ur5e_dof_ids = [
            self.model.jnt_dofadr[self.model.joint(name).id]
            for name in self.joint_names
        ]

        # UR5e actuators (in ctrl order)
        self.actuator_names = [
            "shoulder_pan", "shoulder_lift", "elbow",
            "wrist_1", "wrist_2", "wrist_3",
        ]
        self.actuator_ids = [
            self.model.actuator(name).id for name in self.actuator_names
        ]

        # Joint limits (radians)
        self.joint_range_min = np.array([
            self.model.jnt_range[self.ur5e_dof_ids[i]][0] for i in range(6)
        ])
        self.joint_range_max = np.array([
            self.model.jnt_range[self.ur5e_dof_ids[i]][1] for i in range(6)
        ])

        # ── Re-parent gripper to UR5e wrist_3_link ─────────────────
        w3_id = self.model.body("wrist_3_link").id
        gm_id = self.model.body("gripper_base_mount").id
        self.model.body_parentid[gm_id] = w3_id
        self.model.body_pos[gm_id] = [0.0, 0.1, 0.0]
        self.model.body_quat[gm_id] = [-1.0, 1.0, 0.0, 0.0]

        # ── Re-parent D435i camera to wrist_3_link ─────────────────
        cam_id = self.model.body("d435i").id
        self.model.body_parentid[cam_id] = w3_id
        self.model.body_pos[cam_id] = [0.0, 0.13, 0.1]
        self.model.body_quat[cam_id] = [0.0, 0.0, 0.707107, 0.707107]

        # ── Body & site IDs for Jacobian ───────────────────────────
        self.wrist3_body_id = w3_id
        self.attachment_site_id = self.model.site("attachment_site").id

        # ── Gripper actuator ───────────────────────────────────────
        self.gripper_actuator_id = self.model.actuator("gripper_fingers").id

        # ── D435i camera ID ────────────────────────────────────────
        self.d435i_camera_id = self.model.camera("d435i_rgb_camera").id

        print(f"[MuJoCo] {self.model.njnt} joints, {self.model.nu} actuators "
              f"(UR5e ×6 + gripper ×1)")

        # ── Pygame / gamepad state (initialized after MuJoCo viewer) ─
        self.joystick = None
        self.pygame = None
        self._triggers_separate = False

        # ── Pre-allocate Jacobian buffers ──────────────────────────
        self._jacp_buf = np.zeros((3, self.model.nv))
        self._jacr_buf = np.zeros((3, self.model.nv))

    # ── Pygame / Gamepad ───────────────────────────────────────────

    def _init_pygame(self):
        """Initialize pygame and detect the first joystick."""
        try:
            import pygame
            self.pygame = pygame
        except ImportError:
            print("[Gamepad] pygame not installed. Run: pip install pygame")
            print("[Gamepad] Running in simulation-only mode (no gamepad control).")
            return

        # Use dummy video driver to avoid any display conflicts
        # with MuJoCo's GLFW window (pygame only needs joystick + events)
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        self.pygame.init()
        self.pygame.joystick.init()

        num = self.pygame.joystick.get_count()
        if num == 0:
            print("[Gamepad] No joystick detected. Running in simulation-only mode.")
            return

        self.joystick = self.pygame.joystick.Joystick(0)
        self.joystick.init()
        name = self.joystick.get_name()
        n_axes = self.joystick.get_numaxes()
        n_buttons = self.joystick.get_numbuttons()
        n_hats = self.joystick.get_numhats()

        print(f"[Gamepad] Connected: {name}")
        print(f"[Gamepad]   Axes: {n_axes}  |  Buttons: {n_buttons}  |  Hats: {n_hats}")
        print(f"[Gamepad]   Axis values (idle): "
              f"{', '.join(f'A{i}={self.joystick.get_axis(i):+.2f}' for i in range(min(n_axes, 6)))}")

        # Detect trigger mode: separate axes (Xbox) vs combined (some PS)
        # Xbox: axis 2=L2, axis 5=R2, each [-1 (released) .. 1 (pressed)]
        # PS combined: axis 2 = L2[-1..0] + R2[0..1] on one axis
        self._triggers_separate = (n_axes >= 6)
        if self._triggers_separate:
            print("[Gamepad]   Trigger mode: separate axes (L2=A2, R2=A5)")
        elif n_axes >= 3:
            print("[Gamepad]   Trigger mode: combined axis (A2)")
        else:
            print("[Gamepad]   Trigger mode: none (no trigger axes)")

        # Mutable toggle state (set on button-down events)
        self._teleop_toggle = False
        self._gripper_toggle = False
        self._camera_toggle = False

    def _pump_events(self):
        """Process pygame events. Returns dict with toggle flags."""
        teleop_pressed = False
        gripper_pressed = False
        camera_pressed = False

        for event in self.pygame.event.get():
            if event.type == self.pygame.QUIT:
                return None  # signal to quit
            elif event.type == self.pygame.JOYBUTTONDOWN:
                if event.button == 0:       # A
                    teleop_pressed = True
                elif event.button == 1:     # B
                    gripper_pressed = True
                elif event.button == 2:     # X (secondary camera toggle)
                    camera_pressed = True

        return {
            "teleop": teleop_pressed,
            "gripper": gripper_pressed,
            "camera": camera_pressed,
        }

    def _read_gamepad(self):
        """Read joystick axes, hat, and return structured velocity commands.

        Returns None if no gamepad is connected.
        """
        if self.joystick is None:
            return None

        num_axes = self.joystick.get_numaxes()

        # ── Axes ───────────────────────────────────────────────────
        def axis(i):
            return self.joystick.get_axis(i) if i < num_axes else 0.0

        # Left stick: rotation (roll, pitch)
        lx = apply_deadzone(axis(0))
        ly = apply_deadzone(axis(1))

        # Right stick: translation (X, Y in tool frame)
        rx = apply_deadzone(axis(3)) if num_axes > 3 else 0.0
        ry = apply_deadzone(axis(4)) if num_axes > 4 else 0.0

        # Hat (D-pad): translation Z
        hat_y = 0.0
        if self.joystick.get_numhats() > 0:
            hat = self.joystick.get_hat(0)
            hat_y = float(hat[1])  # +1 up, -1 down, 0 neutral

        # Triggers: yaw
        if self._triggers_separate and num_axes > 5:
            # Separate mode: each trigger [-1 (released) .. 1 (pressed)]
            # Clip to [0, 1] range (only pressed direction matters)
            l2_pressed = max(0.0, axis(2))
            r2_pressed = max(0.0, axis(5))
            yaw = r2_pressed - l2_pressed     # +R2, -L2
        elif num_axes >= 3:
            # Combined mode: axis 2 carries both triggers
            # L2 pulled → raw negative, R2 pulled → raw positive
            yaw = -axis(2)   # L2 → positive yaw, R2 → negative yaw
        else:
            yaw = 0.0

        # ── Buttons ────────────────────────────────────────────────
        # We use events for toggles to get rising-edge detection;
        # here we only read continuous state if needed in future.

        return {
            # Tool-frame linear velocity [m/s]
            "v_tool": np.array([
                rx  * MAX_LINEAR_VEL,   # X: right (+) / left (-)
                -ry * MAX_LINEAR_VEL,   # Y: forward (+) / back (-) [stick up = negative]
                hat_y * MAX_LINEAR_VEL, # Z: up (+) / down (-)
            ]),
            # Tool-frame angular velocity [rad/s] (roll, pitch, yaw)
            "omega_tool": np.array([
                -ly * MAX_ANGULAR_VEL,  # roll  about tool X: left stick Y
                lx  * MAX_ANGULAR_VEL,  # pitch about tool Y: left stick X
                yaw * MAX_ANGULAR_VEL,  # yaw   about tool Z: triggers
            ]),
        }

    # ── Jacobian & IK ──────────────────────────────────────────────

    def _get_jacobian(self):
        """Compute the 6×6 Jacobian at the attachment_site (tool flange).

        Returns J = [J_pos; J_rot] where J_pos maps qdot → linear velocity
        and J_rot maps qdot → angular velocity, both in world frame.
        """
        site_pos = self.data.site_xpos[self.attachment_site_id]

        mujoco.mj_jac(
            self.model, self.data,
            self._jacp_buf, self._jacr_buf,
            site_pos, self.wrist3_body_id,
        )

        J_pos = self._jacp_buf[:, self.ur5e_dof_ids]  # [3, 6]
        J_rot = self._jacr_buf[:, self.ur5e_dof_ids]  # [3, 6]

        return np.vstack([J_pos, J_rot])               # [6, 6]

    def _solve_ik_velocity(self, J, v_world, omega_world):
        """Damped Least Squares IK.

        Solves  dq = Jᵀ (J Jᵀ + λ²I)⁻¹ dx  for the joint velocity
        that best achieves the desired world-frame spatial velocity.

        Args:
            J:           6×6 Jacobian at end-effector
            v_world:     desired linear velocity [3,] in world frame
            omega_world: desired angular velocity [3,] in world frame
        Returns:
            dq: joint velocity [6,] (rad/s)
        """
        dx = np.hstack([v_world, omega_world])  # [6,]

        JT = J.T
        JJT = J @ JT                             # [6, 6]
        A = JJT + DLS_DAMPING**2 * np.eye(6)

        # Solve A @ y = b  →  y, then dq = Jᵀ @ y
        # Numerically more stable than computing pinv(J)
        y = np.linalg.solve(A, dx)
        dq = JT @ y

        # Clamp per-joint velocity for safety
        dq = np.clip(dq, -MAX_JOINT_VEL, MAX_JOINT_VEL)

        return dq

    # ── Main Loop ──────────────────────────────────────────────────

    def run(self):
        """Launch MuJoCo viewer + gamepad teleop loop.

        State machine:
          1. WAITING — UR5e locked at home. Press [A] to engage.
          2. TELEOP  — Full gamepad Cartesian velocity control.
        """
        # Reset to home
        self.data.qpos[self.joint_qpos_ids] = UR5E_HOME
        mujoco.mj_forward(self.model, self.data)

        # State
        teleop_enabled = False
        gripper_closed = False
        d435i_view = False
        q_target = UR5E_HOME.copy()        # persistent joint target, holds position when idle
        last_debug_time = 0.0               # throttle debug prints

        # Keyboard callback (keyboard still works as alternative input)
        force_engage = [False]
        gripper_toggle_key = [False]
        camera_toggle_key = [False]

        def key_callback(keycode: int):
            if keycode == 32:               # SPACE
                force_engage[0] = True
            elif keycode in (71, 103):      # G / g
                gripper_toggle_key[0] = True
            elif keycode in (67, 99):       # C / c
                camera_toggle_key[0] = True

        print("\n" + "=" * 55)
        print("  Gamepad → UR5e Cartesian Teleop  |  Ctrl+C to quit")
        print("  [A] Engage teleop   |  [B] Toggle gripper")
        print("  [C] D435i camera    |  [SPACE] Force engage")
        print("=" * 55)

        with mujoco.viewer.launch_passive(
            self.model, self.data,
            show_left_ui=True, show_right_ui=True,
            key_callback=key_callback,
        ) as viewer:
            viewer.sync()

            # ── Init pygame AFTER MuJoCo viewer owns the GL context ─
            self._init_pygame()

            try:
                while viewer.is_running():
                    t0 = time.time()

                    # ── Handle pygame events ───────────────────
                    if self.pygame is not None:
                        events = self._pump_events()
                        if events is None:  # QUIT event
                            break
                        if events["teleop"]:
                            teleop_enabled = not teleop_enabled
                            if teleop_enabled:
                                # Snapshot current position (no jump on engage)
                                q_target = self.data.qpos[self.joint_qpos_ids].copy()
                                print(f"\n[Teleop] ENGAGED (A button)")
                            else:
                                # Snap back to home on disengage
                                q_target = UR5E_HOME.copy()
                                print(f"\n[Teleop] DISENGAGED (A button)")
                        if events["gripper"]:
                            gripper_closed = not gripper_closed
                            state = "CLOSED" if gripper_closed else "OPEN"
                            print(f"\n[Gripper] {state} (B button)")
                        if events["camera"]:
                            d435i_view = not d435i_view
                            self._switch_camera(viewer, d435i_view)

                    # ── Read gamepad ───────────────────────────
                    gamepad_input = self._read_gamepad()

                    # ── Keyboard overrides ─────────────────────
                    if force_engage[0]:
                        teleop_enabled = True
                        q_target = self.data.qpos[self.joint_qpos_ids].copy()
                        force_engage[0] = False
                        print("\n[Teleop] ENGAGED (SPACE)")
                    if gripper_toggle_key[0]:
                        gripper_closed = not gripper_closed
                        state = "CLOSED" if gripper_closed else "OPEN"
                        print(f"\n[Gripper] {state} (G key)")
                        gripper_toggle_key[0] = False
                    if camera_toggle_key[0]:
                        d435i_view = not d435i_view
                        self._switch_camera(viewer, d435i_view)
                        camera_toggle_key[0] = False

                    # ── Apply control ──────────────────────────
                    if teleop_enabled and gamepad_input is not None:
                        # Get wrist_3_link world orientation
                        R_wrist = self.data.xmat[self.wrist3_body_id].reshape(3, 3)

                        # Tool-frame → world-frame velocity
                        v_tool = gamepad_input["v_tool"]
                        omega_tool = gamepad_input["omega_tool"]

                        # Debug: print non-zero velocities every ~1s
                        now = time.time()
                        stick_active = (np.linalg.norm(v_tool) > 1e-6
                                       or np.linalg.norm(omega_tool) > 1e-6)
                        if stick_active and now - last_debug_time > 0.8:
                            last_debug_time = now
                            print(f"\r[Input] v_tool={np.round(v_tool,3)} "
                                  f"omega_tool={np.round(omega_tool,3)}",
                                  end="", flush=True)

                        if stick_active:
                            # Only compute IK when there's actual input
                            v_world = R_wrist @ v_tool
                            omega_world = R_wrist @ omega_tool
                            J = self._get_jacobian()
                            dq = self._solve_ik_velocity(J, v_world, omega_world)

                            # Integrate persistent target
                            dt = max(time.time() - t0, 0.001)
                            q_target = q_target + dq * dt
                            q_target = np.clip(q_target, self.joint_range_min,
                                               self.joint_range_max)

                    # ── Always command the persistent target ────
                    # (idle stick → q_target unchanged → servo holds position)
                    for i in range(6):
                        self.data.ctrl[self.actuator_ids[i]] = q_target[i]

                    # ── Gripper control (always active) ─────────
                    self.data.ctrl[self.gripper_actuator_id] = \
                        255.0 if gripper_closed else 0.0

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

        if self.pygame is not None:
            self.pygame.quit()
        print("[Teleop] Done.")

    def _switch_camera(self, viewer, d435i_view):
        """Toggle between D435i wrist camera and free view."""
        if d435i_view:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = self.d435i_camera_id
            print("\n[Camera] D435i RGB-D view")
        else:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            print("\n[Camera] Free view")


# ── Entry Point ────────────────────────────────────────────────────────
if __name__ == "__main__":
    teleop = GamepadTeleop()
    teleop.run()
