#!/usr/bin/env python3
"""
Traditional Pick-and-Place Controller (State Machine)

Uses DLS IK to control UR5e end-effector through a 6-stage pick-and-place
pipeline. Runs with MuJoCo viewer for real-time visualization.

Usage:
    python pick_place_controller.py                # Interactive mode
    python pick_place_controller.py --auto          # Auto-loop on start
    python pick_place_controller.py --record        # Record demo data
    python pick_place_controller.py --auto --record # Both

Controls:
    R / Enter  — Run one pick-and-place cycle
    C          — Cycle camera (free / wrist D435i / external RGB-D / overview)
    A          — Toggle auto-loop mode
    D          — Toggle demo recording
    ESC        — Quit

States:
    IDLE       → waiting for user trigger
    APPROACH   → EE moves to safe height above target object
    DESCEND    → EE lowers to grasp height
    GRASP      → close gripper, hold for physics settling
    LIFT       → EE raises straight up
    TRANSPORT  → EE moves to above bin
    RELEASE    → open gripper, object drops into bin
    DONE       → cycle complete, wait for next trigger
"""

import time
import argparse
import pickle
import numpy as np
from enum import Enum, auto
from pathlib import Path

import mujoco
import mujoco.viewer

try:  # supports both `python -m planning...` and direct script execution
    from planning.fruit_task import (
        BANANA_SPAWN_X_RANGE,
        BANANA_SPAWN_Y_RANGE,
        FRUIT_NAMES,
        TARGET_BIN_CENTER_XY,
        TARGET_BIN_INNER_HALF_SIZE_XY,
        fruit_spec,
    )
    from planning.smolvla_contract import (
        ctrl_255_to_closedness,
        make_action as make_smolvla_action,
        make_state as make_smolvla_state,
    )
except ModuleNotFoundError:  # pragma: no cover - direct `python pick_place_controller.py`
    from fruit_task import (
        BANANA_SPAWN_X_RANGE,
        BANANA_SPAWN_Y_RANGE,
        FRUIT_NAMES,
        TARGET_BIN_CENTER_XY,
        TARGET_BIN_INNER_HALF_SIZE_XY,
        fruit_spec,
    )
    from smolvla_contract import (
        ctrl_255_to_closedness,
        make_action as make_smolvla_action,
        make_state as make_smolvla_state,
    )

# ── Paths ──────────────────────────────────────────────────────────
SCENE_XML = str(Path(__file__).resolve().parents[1] / "scenes" /
                "scene_desktop_fruit_pick_place.xml")

# ── Scene Constants (must match scene XML) ─────────────────────────
TABLE_Z = 0.60
OBJECT_NAMES = FRUIT_NAMES

UR5E_JOINT_NAMES = [
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
]
UR5E_ACTUATOR_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow",
    "wrist_1", "wrist_2", "wrist_3",
]
UR5E_HOME = np.array([-np.pi/2, -np.pi/2, -np.pi/2, -np.pi/2, np.pi/2, 0.0])

# A4-symmetric task layout: banana right, A4 placement box left.
BIN_CENTER = np.array([*TARGET_BIN_CENTER_XY, TABLE_Z + 0.044])
BIN_HALF_SIZE = np.array([*TARGET_BIN_INNER_HALF_SIZE_XY, 0.025])
SPAWN_X_RANGE = BANANA_SPAWN_X_RANGE
SPAWN_Y_RANGE = BANANA_SPAWN_Y_RANGE

# IK solver
DLS_LAMBDA = 0.1

# ── Controller Parameters ──────────────────────────────────────────
PINCH_Z_OFFSET = 0.1841352   # m — AG95 gripper_pinch offset from attachment_site
APPROACH_HEIGHT = 0.10       # m above object center for approach (pinch-relative)
GRASP_Z_OFFSET = 0.0         # m offset from object center (0 = center, pinch-relative)
LIFT_HEIGHT = 0.15           # m to lift above grasp point
BIN_APPROACH_HEIGHT = 0.15   # m above bin center for release approach
EE_STEP_SIZE = 0.03          # max EE movement per frame (m)
POSITION_THRESHOLD = 0.015   # m — target reached when error < this
GRASP_HOLD_TIME = 0.6        # seconds to hold after closing gripper
RELEASE_HOLD_TIME = 1.0      # seconds to hold after opening gripper (longer for object to fall)
RELEASE_LIFT = 0.08          # m to lift arm during release (clears falling object)
STATE_TIMEOUT = 8.0          # max seconds per state before abort


class State(Enum):
    IDLE = auto()
    APPROACH = auto()
    DESCEND = auto()
    GRASP = auto()
    LIFT = auto()
    TRANSPORT = auto()
    RELEASE = auto()
    DONE = auto()


class PickPlaceController:
    """State-machine pick-and-place controller with DLS IK control."""

    def __init__(self, scene_xml=SCENE_XML, external_camera_calibration=None):
        # ── Load MuJoCo model ──────────────────────────────────
        self.model = mujoco.MjModel.from_xml_path(scene_xml)
        self.data = mujoco.MjData(self.model)

        # Move UR5e base onto table
        base_id = self.model.body("base").id
        self.model.body_pos[base_id] = [0.0, 0.0, TABLE_Z]

        from teleop.sim_mounts import mount_ag95_at_flange, mount_d435i_aligned_to_park
        mount_ag95_at_flange(self.model)
        mount_d435i_aligned_to_park(self.model)
        self.external_camera_metadata = None
        if external_camera_calibration is not None:
            from teleop.sim_mounts import configure_external_camera_from_calibration
            self.external_camera_metadata = configure_external_camera_from_calibration(
                self.model, self.data, external_camera_calibration
            )

        # ── Index arm joints ───────────────────────────────────
        self.arm_joint_ids = []
        self.arm_qpos_addrs = []
        for name in UR5E_JOINT_NAMES:
            jid = self.model.joint(name).id
            self.arm_joint_ids.append(jid)
            self.arm_qpos_addrs.append(self.model.jnt_qposadr[jid])

        self.arm_actuator_ids = [
            self.model.actuator(n).id for n in UR5E_ACTUATOR_NAMES
        ]
        self.gripper_actuator_id = self.model.actuator("gripper_fingers").id

        # ── Cameras ────────────────────────────────────────────
        self.d435i_camera_id = self.model.camera("d435i_rgb_camera").id
        self.external_camera_id = self.model.camera("external_rgb_camera").id
        self.overview_camera_id = self.model.camera("scene_overview").id

        # ── Index objects ──────────────────────────────────────
        self.object_qpos_addrs = {}
        self.object_qvel_addrs = {}
        for name in OBJECT_NAMES:
            jid = self.model.joint(f"{name}_free").id
            self.object_qpos_addrs[name] = self.model.jnt_qposadr[jid]
            self.object_qvel_addrs[name] = self.model.jnt_dofadr[jid]

        # ── State machine ──────────────────────────────────────
        self.state = State.IDLE
        self.target_object = OBJECT_NAMES[0]
        self.target_ee_pos = np.zeros(3)
        self.grasp_ee_pos = np.zeros(3)
        self.grasp_arm_qpos = np.zeros(6)    # arm qpos to hold during GRASP/RELEASE
        self.state_timer = 0.0
        self.object_attached = False          # kinematic attachment flag
        self.attach_offset = np.zeros(3)      # pinch→object offset when grasped
        self.gripper_closed = False
        self.status_msg = "Ready. Press R to start."
        self.cycle_count = 0
        self.success_count = 0

        # ── Demo recording ─────────────────────────────────────
        self.recording = False
        self.demo_episodes = []
        self.current_episode = []

        # ── Joint range limits for safety ──────────────────────
        self.joint_ranges = []
        for jid in self.arm_joint_ids:
            self.joint_ranges.append((
                self.model.jnt_range[jid][0],
                self.model.jnt_range[jid][1],
            ))

        print(f"[Controller] {self.model.nbody} bodies, "
              f"{len(OBJECT_NAMES)} objects on table")
        print(f"[Controller] Bin: {BIN_HALF_SIZE[0]*2*100:.0f}×"
              f"{BIN_HALF_SIZE[1]*2*100:.0f}×"
              f"{BIN_HALF_SIZE[2]*2*100:.0f} cm inner")

    # ================================================================
    #  IK Solver (Damped Least Squares — same as pick_place_env.py)
    # ================================================================

    def _get_ee_pos(self):
        """End-effector world position (gripper_pinch = between fingers)."""
        return self.data.site("gripper_pinch").xpos.copy()

    def _get_arm_qpos(self):
        return np.array([self.data.qpos[a] for a in self.arm_qpos_addrs])

    def get_smolvla_state(self):
        """Return the exact seven-D state expected by SmolVLA."""
        gripper = ctrl_255_to_closedness(self.data.ctrl[self.gripper_actuator_id])
        return make_smolvla_state(self._get_arm_qpos(), gripper)

    def get_smolvla_action(self):
        """Expose the controller's current joint/gripper command for demos."""
        return make_smolvla_action(
            self._get_arm_qpos(),
            1.0 if self.gripper_closed else 0.0,
        )

    def _set_arm_qpos(self, q):
        """Set arm joint positions, clipped to joint limits."""
        for i, addr in enumerate(self.arm_qpos_addrs):
            lo, hi = self.joint_ranges[i]
            self.data.qpos[addr] = np.clip(q[i], lo, hi)

    def _get_ee_jacobian(self):
        """6×n Jacobian at attachment_site, sliced to arm DoFs."""
        site_id = self.model.site("attachment_site").id
        jac = np.zeros((6, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jac[:3], jac[3:], site_id)
        arm_dofs = [self.model.jnt_dofadr[jid] for jid in self.arm_joint_ids]
        return jac[:, arm_dofs]

    def _ik_delta_ee(self, delta_pos):
        """DLS IK: desired EE delta (world) → joint deltas."""
        J = self._get_ee_jacobian()
        J_pos = J[:3, :]
        JT = J_pos.T
        A = J_pos @ JT + (DLS_LAMBDA ** 2) * np.eye(3)
        dq = JT @ np.linalg.solve(A, delta_pos)
        return np.clip(dq, -0.5, 0.5)

    # ================================================================
    #  Object Helpers
    # ================================================================

    def _get_object_pos(self, name):
        """Object body world position (from free joint qpos)."""
        addr = self.object_qpos_addrs[name]
        return self.data.qpos[addr:addr+3].copy()

    def _get_object_center_z(self, name):
        """Fruit grasp-center Z from the shared task geometry metadata."""
        return self._get_object_pos(name)[2] + fruit_spec(name).grasp_center_z_offset

    def _randomize_object(self, name):
        """Place object at random position on table."""
        x = np.random.uniform(*SPAWN_X_RANGE)
        y = np.random.uniform(*SPAWN_Y_RANGE)
        addr = self.object_qpos_addrs[name]
        self.data.qpos[addr:addr+3] = [x, y, fruit_spec(name).spawn_z]
        self.data.qpos[addr+3:addr+7] = fruit_spec(name).spawn_quat_wxyz
        vel_addr = self.object_qvel_addrs[name]
        self.data.qvel[vel_addr:vel_addr+6] = 0.0

    def _object_in_bin(self, name):
        """Check if object has settled inside the bin.

        Uses object bottom height (accounting for collision geom offset
        and half-height) against bin floor, plus XY within walls.
        """
        pos = self._get_object_pos(name)
        # The shared primitive geometry owns this value; no fruit-specific
        # controller branch is allowed here.
        bottom_z = pos[2] - fruit_spec(name).bottom_z_offset

        in_xy = (abs(pos[0] - BIN_CENTER[0]) < BIN_HALF_SIZE[0] and
                 abs(pos[1] - BIN_CENTER[1]) < BIN_HALF_SIZE[1])
        # Object bottom should be near the bin floor
        bin_floor_z = BIN_CENTER[2] - BIN_HALF_SIZE[2]
        on_floor = abs(bottom_z - bin_floor_z) < 0.04

        return in_xy and on_floor

    def _settle_objects(self, steps=200):
        """Hold arm at home while objects settle onto table."""
        base_id = self.model.body("base").id
        for _ in range(steps):
            self.model.body_pos[base_id] = [0.0, 0.0, TABLE_Z]
            self._set_arm_qpos(UR5E_HOME)
            for jid in self.arm_joint_ids:
                self.data.qvel[self.model.jnt_dofadr[jid]] = 0.0
            self.data.ctrl[self.gripper_actuator_id] = 0.0
            mujoco.mj_step(self.model, self.data)

    # ================================================================
    #  EE Position Control
    # ================================================================

    def _hold_arm_position(self):
        """Zero arm joint velocities to resist gravity (kinematic hold)."""
        for jid in self.arm_joint_ids:
            self.data.qvel[self.model.jnt_dofadr[jid]] = 0.0

    def _move_ee_to_target(self):
        """Single-step move toward target_ee_pos.

        Target is specified in PINCH-SITE frame (where we want the
        gripper fingers).  Error is measured at the pinch site, but
        IK is solved using the wrist (attachment_site) Jacobian —
        the rigid offset cancels to first order, so the servo loop
        converges correctly regardless of arm posture.
        """
        desired = self.target_ee_pos
        actual = self.data.site("gripper_pinch").xpos
        error = desired - actual
        dist = np.linalg.norm(error)

        if dist < POSITION_THRESHOLD:
            self._hold_arm_position()
            return True

        # Clip to max step size
        if dist > EE_STEP_SIZE:
            error = error / dist * EE_STEP_SIZE

        dq = self._ik_delta_ee(error)
        q_next = self._get_arm_qpos() + dq
        self._set_arm_qpos(q_next)
        self._hold_arm_position()

        return False

    # ================================================================
    #  State Machine
    # ================================================================

    def _transition_to(self, state):
        """Enter a new state, resetting the timer."""
        self.state = state
        self.state_timer = 0.0

    def _update_moving_targets(self):
        """Dynamically update target_ee_pos for tracking states.

        All targets are in PINCH-SITE space — the servo loop in
        _move_ee_to_target measures error at gripper_pinch and
        corrects via the wrist Jacobian.
        """
        obj_pos = self._get_object_pos(self.target_object)
        obj_cz = self._get_object_center_z(self.target_object)
        obj_xy = obj_pos[:2]

        if self.state == State.APPROACH:
            self.target_ee_pos = np.array([
                obj_xy[0], obj_xy[1],
                obj_cz + APPROACH_HEIGHT,
            ])
        elif self.state == State.DESCEND:
            self.target_ee_pos = np.array([
                obj_xy[0], obj_xy[1],
                obj_cz + GRASP_Z_OFFSET,
            ])
        elif self.state == State.LIFT:
            self.target_ee_pos = self.grasp_ee_pos.copy()
            self.target_ee_pos[2] += LIFT_HEIGHT
        elif self.state == State.TRANSPORT:
            self.target_ee_pos = BIN_CENTER.copy()
            self.target_ee_pos[2] += BIN_APPROACH_HEIGHT

    def _step_state_machine(self, dt):
        """Advance the state machine by dt seconds."""
        self.state_timer += dt

        # ── Timeout check ─────────────────────────────────────
        if (self.state_timer > STATE_TIMEOUT
                and self.state not in (State.IDLE, State.DONE)):
            self.status_msg = f"✗ TIMEOUT in {self.state.name}"
            self.gripper_closed = False
            self.object_attached = False
            self._transition_to(State.DONE)
            return

        if self.state == State.IDLE:
            pass

        elif self.state == State.APPROACH:
            if self._move_ee_to_target():
                self.status_msg = "APPROACH ✓ → DESCEND"
                self._transition_to(State.DESCEND)

        elif self.state == State.DESCEND:
            if self._move_ee_to_target():
                self.grasp_ee_pos = self._get_ee_pos()
                self.grasp_arm_qpos = self._get_arm_qpos()
                self.status_msg = "DESCEND ✓ → GRASP"
                self._transition_to(State.GRASP)

        elif self.state == State.GRASP:
            self.gripper_closed = True
            # Hold arm at the grasp position against gravity
            self._set_arm_qpos(self.grasp_arm_qpos)
            self._hold_arm_position()
            if self.state_timer >= GRASP_HOLD_TIME:
                # Check object is near the gripper pinch site
                pinch_pos = self.data.site("gripper_pinch").xpos.copy()
                obj_pos = self._get_object_pos(self.target_object)
                if np.linalg.norm(obj_pos - pinch_pos) < 0.10:
                    # Kinematic attach: record offset, object follows pinch
                    self.object_attached = True
                    self.attach_offset = obj_pos - pinch_pos
                    self.status_msg = "GRASP ✓ → LIFT"
                    self._transition_to(State.LIFT)
                else:
                    self.status_msg = (
                        f"✗ GRASP FAILED: "
                        f"{self.target_object} too far from EE"
                    )
                    self.gripper_closed = False
                    self._transition_to(State.DONE)

        elif self.state == State.LIFT:
            if self._move_ee_to_target():
                self.status_msg = "LIFT ✓ → TRANSPORT"
                self._transition_to(State.TRANSPORT)

        elif self.state == State.TRANSPORT:
            if self._move_ee_to_target():
                self.grasp_arm_qpos = self._get_arm_qpos()  # save for RELEASE hold
                self.grasp_ee_pos = self._get_ee_pos()       # save release pinch pos
                self.status_msg = "TRANSPORT ✓ → RELEASE"
                self._transition_to(State.RELEASE)
            # Drop detection
            obj_pos = self._get_object_pos(self.target_object)
            if obj_pos[2] < TABLE_Z - 0.15:
                self.status_msg = (
                    f"✗ DROPPED: {self.target_object} fell off table"
                )
                self.gripper_closed = False
                self._transition_to(State.DONE)

        elif self.state == State.RELEASE:
            self.gripper_closed = False
            self.object_attached = False  # detach object → physics takes over
            # Phase 1: lift arm to clear falling object
            if self.state_timer < 0.3:
                self.target_ee_pos = self.grasp_ee_pos.copy()
                self.target_ee_pos[2] += RELEASE_LIFT
                self._move_ee_to_target()
                self.grasp_arm_qpos = self._get_arm_qpos()
            # Phase 2: hold lifted position, let object settle
            else:
                self._set_arm_qpos(self.grasp_arm_qpos)
                self._hold_arm_position()
            if self.state_timer >= RELEASE_HOLD_TIME:
                success = self._object_in_bin(self.target_object)
                self.cycle_count += 1
                if success:
                    self.success_count += 1
                    self.status_msg = (
                        f"✓ SUCCESS ({self.success_count}/"
                        f"{self.cycle_count}): {self.target_object} in bin!"
                    )
                else:
                    self.status_msg = (
                        f"⚠ MISS ({self.success_count}/"
                        f"{self.cycle_count}): {self.target_object} missed bin"
                    )
                # Save demo episode
                if self.recording and self.current_episode:
                    self.demo_episodes.append({
                        "target": self.target_object,
                        "steps": self.current_episode,
                    })
                    self.current_episode = []
                    print(f"\n[Demo] Episode {len(self.demo_episodes)} saved "
                          f"({len(self.demo_episodes[-1]['steps'])} steps)")
                self._transition_to(State.DONE)

        elif self.state == State.DONE:
            pass

    # ================================================================
    #  Cycle Control
    # ================================================================

    def _start_cycle(self, target_object=None):
        """Begin a new pick-and-place cycle."""
        if target_object is None:
            target_object = np.random.choice(OBJECT_NAMES)
        self.target_object = target_object

        obj_pos = self._get_object_pos(self.target_object)
        obj_cz = self._get_object_center_z(self.target_object)

        self.target_ee_pos = np.array([
            obj_pos[0], obj_pos[1],
            obj_cz + APPROACH_HEIGHT,
        ])

        self.gripper_closed = False
        self.object_attached = False
        self.status_msg = (
            f"→ APPROACH: {self.target_object} "
            f"@ [{obj_pos[0]:.2f}, {obj_pos[1]:.2f}, {obj_cz:.2f}]"
        )
        self._transition_to(State.APPROACH)
        self.current_episode = []

    # ================================================================
    #  Main Loop
    # ================================================================

    def run(self, auto_loop=False, record=False):
        """Run the controller with MuJoCo viewer."""
        # ── Init scene ─────────────────────────────────────────
        self._set_arm_qpos(UR5E_HOME)
        for name in OBJECT_NAMES:
            self._randomize_object(name)
        mujoco.mj_forward(self.model, self.data)
        self._settle_objects()
        mujoco.mj_forward(self.model, self.data)

        self.recording = record
        auto = [auto_loop]

        # ── Mutable flags (set in viewer thread) ───────────────
        trigger_cycle = [False]
        camera_cycle = [False]

        def key_callback(keycode):
            if keycode in (82, 114, 257):     # R / r / Enter
                trigger_cycle[0] = True
            elif keycode in (67, 99):          # C / c
                camera_cycle[0] = True
            elif keycode in (65, 97):          # A / a
                auto[0] = not auto[0]
                print(f"\n[Auto-loop] {'ON' if auto[0] else 'OFF'}")
            elif keycode in (68, 100):         # D / d
                self.recording = not self.recording
                print(f"\n[Recording] {'ON' if self.recording else 'OFF'} "
                      f"({len(self.demo_episodes)} episodes saved)")

        # ── Print header ───────────────────────────────────────
        print("\n" + "=" * 55)
        print("  Traditional Pick-and-Place Controller")
        print("  [R/Enter] Run one cycle   |  [C] Cycle camera (wrist/external)")
        print("  [A] Toggle auto-loop       |  [D] Toggle recording")
        print("  [ESC] Quit")
        print("=" * 55)
        print(f"  Objects: {', '.join(OBJECT_NAMES)}")
        print(f"  Bin: {BIN_HALF_SIZE[0]*2*100:.0f}×"
              f"{BIN_HALF_SIZE[1]*2*100:.0f}×"
              f"{BIN_HALF_SIZE[2]*2*100:.0f} cm inner")
        print(f"  IK: DLS λ={DLS_LAMBDA}, "
              f"step={EE_STEP_SIZE*100:.0f}cm, "
              f"thresh={POSITION_THRESHOLD*100:.0f}cm")
        print(f"  Recording: {'ON' if self.recording else 'OFF'}")
        print("=" * 55)

        camera_mode = [0]  # 0=free, 1=wrist D435i, 2=external, 3=overview
        frame = 0

        with mujoco.viewer.launch_passive(
            self.model, self.data,
            show_left_ui=True, show_right_ui=True,
            key_callback=key_callback,
        ) as viewer:
            viewer.sync()

            try:
                while viewer.is_running():
                    t0 = time.time()
                    frame += 1

                    # ── Camera toggle ──────────────────────────
                    if camera_cycle[0]:
                        camera_mode[0] = (camera_mode[0] + 1) % 4
                        if camera_mode[0] == 0:
                            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                        elif camera_mode[0] == 1:
                            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                            viewer.cam.fixedcamid = self.d435i_camera_id
                        elif camera_mode[0] == 2:
                            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                            viewer.cam.fixedcamid = self.external_camera_id
                        else:
                            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                            viewer.cam.fixedcamid = self.overview_camera_id
                        labels = ["Free", "D435i wrist", "External RGB-D", "Overview"]
                        print(f"\n[Camera] {labels[camera_mode[0]]}")
                        camera_cycle[0] = False

                    # ── Trigger cycle ───────────────────────────
                    if trigger_cycle[0]:
                        if self.state in (State.IDLE, State.DONE):
                            # Pick the OTHER object for variety
                            others = [
                                o for o in OBJECT_NAMES
                                if o != self.target_object
                            ]
                            target = others[0] if others else self.target_object
                            self._start_cycle(target)
                        trigger_cycle[0] = False

                    # ── Auto-loop ───────────────────────────────
                    if auto[0] and self.state == State.DONE:
                        others = [
                            o for o in OBJECT_NAMES
                            if o != self.target_object
                        ]
                        target = others[0] if others else self.target_object
                        # Randomize the previously-placed object
                        self._randomize_object(self.target_object)
                        self._settle_objects(100)
                        mujoco.mj_forward(self.model, self.data)
                        self._start_cycle(target)

                    # ── Update moving targets ────────────────────
                    self._update_moving_targets()

                    # ── State machine ────────────────────────────
                    self._step_state_machine(self.model.opt.timestep)

                    # ── Gripper control ──────────────────────────
                    self.data.ctrl[self.gripper_actuator_id] = (
                        255.0 if self.gripper_closed else 0.0
                    )

                    # ── Hold arm at home during IDLE ─────────────
                    if self.state == State.IDLE:
                        self._set_arm_qpos(UR5E_HOME)
                        for jid in self.arm_joint_ids:
                            self.data.qvel[
                                self.model.jnt_dofadr[jid]
                            ] = 0.0

                    # ── Record demo step ─────────────────────────
                    if (self.recording
                            and self.state not in (State.IDLE, State.DONE)):
                        self.current_episode.append({
                            "ee_pos": self._get_ee_pos(),
                            "gripper": 1.0 if self.gripper_closed else 0.0,
                            # Kept alongside legacy Cartesian fields so these
                            # deterministic plans can seed SmolVLA-format
                            # demonstrations without an IK reconstruction.
                            "smolvla_state": self.get_smolvla_state(),
                            "smolvla_action": self.get_smolvla_action(),
                            "target_object": self.target_object,
                            "object_pos": self._get_object_pos(
                                self.target_object
                            ),
                            "target_ee": self.target_ee_pos.copy(),
                            "state": self.state.name,
                        })

                    # ── Kinematic attachment: object follows pinch ──
                    if self.object_attached:
                        pinch = self.data.site("gripper_pinch").xpos.copy()
                        new_obj_pos = pinch + self.attach_offset
                        addr = self.object_qpos_addrs[self.target_object]
                        self.data.qpos[addr:addr+3] = new_obj_pos
                        # Keep object orientation
                        vel_addr = self.object_qvel_addrs[self.target_object]
                        self.data.qvel[vel_addr:vel_addr+6] = 0.0

                    # ── Step physics ──────────────────────────────
                    mujoco.mj_step(self.model, self.data)

                    # ── Status print ──────────────────────────────
                    if frame % 45 == 0:
                        ee = self._get_ee_pos()
                        obj_pos = self._get_object_pos(self.target_object)
                        dist = np.linalg.norm(ee - self.target_ee_pos)
                        status = (
                            f"[{self.state.name:9s}] "
                            f"EE→target: {dist*100:.1f}cm | "
                            f"Gripper: {'CLOSED' if self.gripper_closed else 'OPEN'} | "
                            f"Obj: {self.target_object}"
                        )
                        print(f"\r{status}", end="", flush=True)

                    # ── Render ────────────────────────────────────
                    viewer.sync()

                    # ── ~60 Hz ────────────────────────────────────
                    elapsed = time.time() - t0
                    if elapsed < 0.015:
                        time.sleep(0.015 - elapsed)

            except KeyboardInterrupt:
                print("\n[Controller] Interrupted.")

        # ── Save demos ──────────────────────────────────────────
        if self.demo_episodes:
            demo_dir = Path("demos")
            demo_dir.mkdir(exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filepath = demo_dir / f"demos_{timestamp}.pkl"
            with open(filepath, "wb") as f:
                pickle.dump(self.demo_episodes, f)
            print(f"\n[Demo] {len(self.demo_episodes)} episodes → {filepath}")

        print(
            f"[Controller] Done. "
            f"Success: {self.success_count}/{self.cycle_count}"
        )


# ── Entry Point ────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Traditional Pick-and-Place Controller"
    )
    parser.add_argument(
        "--auto", action="store_true",
        help="Start in auto-loop mode"
    )
    parser.add_argument(
        "--record", action="store_true",
        help="Record demonstration data for imitation learning"
    )
    parser.add_argument(
        "--external-camera-calibration", type=Path, default=None,
        help="validated eye-to-hand calibration JSON for external_rgb_camera",
    )
    args = parser.parse_args()

    controller = PickPlaceController(
        external_camera_calibration=args.external_camera_calibration
    )
    controller.run(auto_loop=args.auto, record=args.record)
