"""
Gymnasium RL Environment: MuJoCo Desktop Pick-and-Place

UR5e + DH Robotics AG95 + calibrated D435i on a large desk with fruit objects.
The default action space is the seven-dimensional joint-space contract used by
SmolVLA: six UR5e joint targets plus gripper closedness.

Usage:
    env = PickPlaceEnv(render_mode="human")
    obs, info = env.reset()
    obs, reward, term, trunc, info = env.step(action)

Dependencies: mujoco, gymnasium, numpy
"""

import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from collections import deque

from planning.ag95_physical import (
    pad_midpoint_local,
    pinch_position,
    sync_reference_sites,
    tool_frame_in_base,
    tool_rotation,
)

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
        add_bounded_residual,
        ctrl_255_to_closedness,
        make_action as make_smolvla_action,
        make_state as make_smolvla_state,
        split_action as split_smolvla_action,
    )
except ModuleNotFoundError:  # pragma: no cover - direct `python pick_place_env.py`
    from fruit_task import (
        BANANA_SPAWN_X_RANGE,
        BANANA_SPAWN_Y_RANGE,
        FRUIT_NAMES,
        TARGET_BIN_CENTER_XY,
        TARGET_BIN_INNER_HALF_SIZE_XY,
        fruit_spec,
    )
    from smolvla_contract import (
        add_bounded_residual,
        ctrl_255_to_closedness,
        make_action as make_smolvla_action,
        make_state as make_smolvla_state,
        split_action as split_smolvla_action,
    )

# ── Paths ──────────────────────────────────────────────────────────
_SCENE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE_XML = os.path.join(_SCENE_DIR, "scenes", "scene_desktop_fruit_pick_place.xml")

# ── Constants ──────────────────────────────────────────────────────
OBJECT_NAMES = FRUIT_NAMES

UR5E_JOINT_NAMES = [
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
]
UR5E_ACTUATOR_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow",
    "wrist_1", "wrist_2", "wrist_3",
]
GRIPPER_ACTUATOR = "gripper_fingers"

# UR5e home pose (original, matches GELLO calibration)
UR5E_HOME = np.array([-np.pi/2, -np.pi/2, -np.pi/2, -np.pi/2, np.pi/2, 0.0])

# Table config (must match scene XML)
TABLE_Z = 0.60  # table surface z (UR5e base sits on this)

# A4-symmetric task layout: banana on the right; A4 placement box on the left.
SPAWN_X_RANGE = BANANA_SPAWN_X_RANGE
SPAWN_Y_RANGE = BANANA_SPAWN_Y_RANGE
BIN_CENTER = np.array([*TARGET_BIN_CENTER_XY, TABLE_Z + 0.044])
BIN_HALF_SIZE = np.array([*TARGET_BIN_INNER_HALF_SIZE_XY, 0.025])

# DLS IK parameters
DLS_LAMBDA = 0.1
IK_MAX_ITER = 10
IK_TOL = 1e-4

# Episode config
DEFAULT_MAX_STEPS = 200
STEPS_PER_POLICY = 10


class PickPlaceEnv(gym.Env):
    """
    Pick-and-Place RL Environment.

    Planner observation (flat, 22 dims):
        [ee_pos(3), ee_quat(4), gripper_state(1),
         target_obj_pos(3), target_obj_vel(3),
         nearest_distractor_pos(3),
         bin_pos(3), bin_vec_ee(2)]  # bin direction from EE (xy)

    Default action (`control_mode="smolvla_joint"`, 7 dims):
        [q0, q1, q2, q3, q4, q5, gripper_closedness]
        The six entries are absolute UR5e joint targets in radians; gripper
        closedness is [0, 1], exactly as in the deployed SmolVLA action chunk.

    `control_mode="cartesian_delta"` retains the former four-dimensional
    [dx, dy, dz, gripper_cmd] interface only for legacy experiments.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self,
                 scene_xml=SCENE_XML,
                 render_mode=None,
                 max_episode_steps=DEFAULT_MAX_STEPS,
                 steps_per_policy=STEPS_PER_POLICY,
                 reward_scale=1.0,
                 domain_randomization=True,
                 control_mode="smolvla_joint",
                 external_camera_calibration=None):
        super().__init__()

        self.scene_xml = scene_xml
        self.max_episode_steps = max_episode_steps
        self.steps_per_policy = steps_per_policy
        self.reward_scale = reward_scale
        self.domain_randomization = domain_randomization
        if control_mode not in {"smolvla_joint", "cartesian_delta"}:
            raise ValueError("control_mode must be 'smolvla_joint' or 'cartesian_delta'")
        self.control_mode = control_mode
        self.external_camera_calibration = external_camera_calibration

        # ── Load MuJoCo model ──────────────────────────────────
        self.model = mujoco.MjModel.from_xml_path(scene_xml)
        self.data = mujoco.MjData(self.model)

        # ── Move UR5e base onto table ─────────────────────────
        base_id = self.model.body("base").id
        self.model.body_pos[base_id] = [0.0, 0.0, TABLE_Z]

        from teleop.sim_mounts import mount_d435i_aligned_to_park
        # The fruit scene compiles AG95 directly under wrist_3_link.  Do not
        # alter its body parent after model compilation: that would sever the
        # fixed flange chain and invalidate the contact kinematics.
        mount_d435i_aligned_to_park(self.model)
        self.external_camera_metadata = None
        if external_camera_calibration is not None:
            from teleop.sim_mounts import configure_external_camera_from_calibration
            self.external_camera_metadata = configure_external_camera_from_calibration(
                self.model, self.data, external_camera_calibration
            )

        # ── Index joints and actuators ─────────────────────────
        self.arm_joint_ids = []
        self.arm_qpos_addrs = []
        for name in UR5E_JOINT_NAMES:
            jid = self.model.joint(name).id
            self.arm_joint_ids.append(jid)
            self.arm_qpos_addrs.append(self.model.jnt_qposadr[jid])
        self.joint_ranges = np.asarray([
            self.model.jnt_range[jid] for jid in self.arm_joint_ids
        ], dtype=np.float32)

        self.arm_actuator_ids = []
        for name in UR5E_ACTUATOR_NAMES:
            self.arm_actuator_ids.append(self.model.actuator(name).id)

        self.gripper_actuator_id = self.model.actuator(GRIPPER_ACTUATOR).id
        self.wrist_camera_id = self.model.camera("d435i_rgb_camera").id
        self.external_camera_id = self.model.camera("external_rgb_camera").id

        # ── Index objects ──────────────────────────────────────
        self.object_qpos_addrs = {}
        self.object_qvel_addrs = {}
        for name in OBJECT_NAMES:
            jid = self.model.joint(f"{name}_free").id
            self.object_qpos_addrs[name] = self.model.jnt_qposadr[jid]
            self.object_qvel_addrs[name] = self.model.jnt_dofadr[jid]
        self.object_names = OBJECT_NAMES

        # ── Observation space (flat) ───────────────────────────
        # ee_pos(3) + ee_quat(4) + gripper(1) + target_obj_pos(3)
        # + target_obj_vel(3) + distractor_obj_pos(3) + bin_pos(3)
        # + bin_dir_from_ee(2) = 22
        obs_dim = 3 + 4 + 1 + 3 + 3 + 3 + 3 + 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # ── Action space ───────────────────────────────────────
        if self.control_mode == "smolvla_joint":
            self.action_space = spaces.Box(
                low=np.concatenate((self.joint_ranges[:, 0], [0.0])).astype(np.float32),
                high=np.concatenate((self.joint_ranges[:, 1], [1.0])).astype(np.float32),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Box(
                low=np.array([-0.05, -0.05, -0.05, -1.0], dtype=np.float32),
                high=np.array([0.05, 0.05, 0.05, 1.0], dtype=np.float32),
                dtype=np.float32,
            )

        # ── Viewer ─────────────────────────────────────────────
        self.viewer = None
        self.render_mode = render_mode

        # ── Episode state ──────────────────────────────────────
        self.steps = 0
        self.target_object = OBJECT_NAMES[0]
        self.last_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.last_joint_delta = np.zeros(6, dtype=np.float32)
        self.prev_ee_pos = np.zeros(3)
        self.ee_vel_history = deque(maxlen=5)

    def sync_ag95_reference_sites(self) -> np.ndarray:
        """Update compatibility TCP sites to the real moving AG95 pad midpoint."""
        midpoint = sync_reference_sites(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        return midpoint

    def settle_ag95_gripper(self, ctrl: float, *, steps: int = 300) -> None:
        """Let the physical AG95 settle at a requested 0--255 command.

        This prevents an episode reset from reporting a half-closed aperture
        merely because the passive linkage did not have enough substeps to
        relax before perception begins.
        """
        if steps <= 0:
            raise ValueError("steps must be positive")
        self.data.ctrl[self.gripper_actuator_id] = float(np.clip(ctrl, 0.0, 255.0))
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)
        self.sync_ag95_reference_sites()

    def gripper_pinch_position(self) -> np.ndarray:
        """Return the physical midpoint of the two AG95 collision pads."""
        return pinch_position(self.model, self.data)

    def gripper_tool_rotation(self) -> np.ndarray:
        """Return the physical pad-derived AG95 tool orientation in world axes."""
        return tool_rotation(self.model, self.data)

    def gripper_pinch_offset_in_attachment(self) -> np.ndarray:
        """Return the current physical pinch offset expressed in attachment axes."""
        base_id = self.model.body("ag95_base_link").id
        attachment_rotation = self.data.site("attachment_site").xmat.reshape(3, 3)
        base_rotation = self.data.xmat[base_id].reshape(3, 3)
        base_origin_in_attachment = attachment_rotation.T @ (
            self.data.xpos[base_id] - self.data.site("attachment_site").xpos
        )
        return base_origin_in_attachment + attachment_rotation.T @ base_rotation @ (
            pad_midpoint_local(self.model, self.data)
        )

    def gripper_tool_frame_in_attachment(self) -> np.ndarray:
        """Return the AG95 pad-derived tool axes expressed in attachment axes."""
        base_id = self.model.body("ag95_base_link").id
        attachment_rotation = self.data.site("attachment_site").xmat.reshape(3, 3)
        base_rotation = self.data.xmat[base_id].reshape(3, 3)
        return attachment_rotation.T @ base_rotation @ tool_frame_in_base(self.model, self.data)

    # ================================================================
    #  IK Solver (Damped Least Squares)
    # ================================================================

    def _get_ee_jacobian(self):
        """Get 6x6 end-effector Jacobian at attachment_site (body-centered)."""
        site_id = self.model.site("attachment_site").id
        jac = np.zeros((6, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jac[:3], jac[3:], site_id)
        arm_dofs = [self.model.jnt_dofadr[jid] for jid in self.arm_joint_ids]
        return jac[:, arm_dofs]

    def _ik_delta_ee(self, delta_pos, delta_rpy=None):
        """DLS IK: delta end-effector position → delta joint angles."""
        J = self._get_ee_jacobian()

        if delta_rpy is None:
            J_pos = J[:3, :]
            J_T = J_pos.T
            A = J_pos @ J_T + (DLS_LAMBDA ** 2) * np.eye(3)
            dq = J_T @ np.linalg.solve(A, delta_pos)
        else:
            delta_full = np.concatenate([delta_pos, delta_rpy])
            J_T = J.T
            A = J @ J_T + (DLS_LAMBDA ** 2) * np.eye(6)
            dq = J_T @ np.linalg.solve(A, delta_full)

        dq = np.clip(dq, -0.5, 0.5)
        return dq

    def _get_ee_pos(self):
        """Get end-effector world position (attachment_site)."""
        return self.data.site("attachment_site").xpos.copy()

    def _get_ee_quat(self):
        """Get end-effector orientation as quaternion [w, x, y, z]."""
        return self.data.body("wrist_3_link").xquat.copy()

    def get_smolvla_state(self):
        """Return the deployed SmolVLA state: six measured joints + gripper."""
        q = np.asarray([self.data.qpos[addr] for addr in self.arm_qpos_addrs])
        gripper = ctrl_255_to_closedness(self.data.ctrl[self.gripper_actuator_id])
        return make_smolvla_state(q, gripper)

    def make_smolvla_action(self, joint_targets, gripper_closedness):
        """Validate one planner command against the shared seven-D contract."""
        joint_targets = np.clip(
            np.asarray(joint_targets, dtype=np.float32),
            self.joint_ranges[:, 0], self.joint_ranges[:, 1],
        )
        return make_smolvla_action(joint_targets, gripper_closedness)

    def step_residual(self, reference_action, residual_action):
        """Execute a bounded RL residual on top of a planner joint reference."""
        if self.control_mode != "smolvla_joint":
            raise RuntimeError("residual execution requires control_mode='smolvla_joint'")
        return self.step(add_bounded_residual(reference_action, residual_action))

    # ================================================================
    #  Observation
    # ================================================================

    def _get_obs(self):
        """Build flat observation vector."""
        ee_pos = self._get_ee_pos()
        ee_quat = self._get_ee_quat()
        gripper_state = np.array([self.data.ctrl[self.gripper_actuator_id] / 255.0],
                                 dtype=np.float32)

        # Target object state
        target_qpos_addr = self.object_qpos_addrs[self.target_object]
        target_qvel_addr = self.object_qvel_addrs[self.target_object]
        target_obj_pos = self.data.qpos[target_qpos_addr:target_qpos_addr+3].copy()
        target_obj_vel = self.data.qvel[target_qvel_addr:target_qvel_addr+3].copy()

        # 2 nearest distractor objects
        other_positions = []
        for name in OBJECT_NAMES:
            if name != self.target_object:
                addr = self.object_qpos_addrs[name]
                other_positions.append(self.data.qpos[addr:addr+3].copy())
        other_positions.sort(key=lambda p: np.linalg.norm(p - ee_pos))
        distractor_pos = np.concatenate(other_positions[:1]) if other_positions else np.zeros(3)

        # Bin relative to EE
        bin_dir = BIN_CENTER[:2] - ee_pos[:2]
        bin_dir_norm = np.linalg.norm(bin_dir)
        if bin_dir_norm > 1e-6:
            bin_dir = bin_dir / (bin_dir_norm + 1.0)

        return np.concatenate([
            ee_pos.astype(np.float32),
            ee_quat.astype(np.float32),
            gripper_state,
            target_obj_pos.astype(np.float32),
            target_obj_vel.astype(np.float32),
            distractor_pos.astype(np.float32),
            BIN_CENTER.astype(np.float32),
            bin_dir.astype(np.float32),
        ]).astype(np.float32)

    # ================================================================
    #  Reward
    # ================================================================

    def _compute_reward(self):
        """Staged pick-and-place reward."""
        ee_pos = self._get_ee_pos()
        target_qpos_addr = self.object_qpos_addrs[self.target_object]
        obj_pos = self.data.qpos[target_qpos_addr:target_qpos_addr+3].copy()
        gripper_cmd = self.data.ctrl[self.gripper_actuator_id]
        obj_z = obj_pos[2]

        dist_ee_obj = np.linalg.norm(ee_pos - obj_pos)
        dist_obj_bin_xy = np.linalg.norm(obj_pos[:2] - BIN_CENTER[:2])

        reward = 0.0

        # Stage 1: Approach → -distance(ee, object)
        r_approach = -dist_ee_obj * 2.0
        reward += r_approach

        # Stage 2: Grasp bonus (gripper closed near object)
        if dist_ee_obj < 0.05 and gripper_cmd > 150:
            reward += 2.0

        # Stage 3: Lift reward (object above table while grasped)
        if gripper_cmd > 150 and obj_z > TABLE_Z + 0.02:
            reward += (obj_z - TABLE_Z) * 10.0

        # Stage 4: Transport → -distance(object, bin)
        if obj_z > TABLE_Z + 0.03:
            reward += -dist_obj_bin_xy * 3.0

        # Success: object in bin with gripper open
        if dist_obj_bin_xy < 0.05 and obj_z > TABLE_Z and gripper_cmd < 50:
            reward += 50.0

        # Drop penalty (object falls below table level significantly)
        if obj_z < TABLE_Z - 0.3:
            reward -= 20.0

        # Action regularization: absolute joint targets are not penalized;
        # only their single-policy-step change is.
        if self.control_mode == "smolvla_joint":
            reward -= 0.005 * np.sum(np.square(self.last_joint_delta))
        else:
            reward -= 0.005 * np.sum(np.square(self.last_action[:3]))

        return reward

    # ================================================================
    #  Reset
    # ================================================================

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        # Re-apply UR5e base position (mj_resetData resets body_pos)
        base_id = self.model.body("base").id
        self.model.body_pos[base_id] = [0.0, 0.0, TABLE_Z]

        # Set arm to home pose
        for i, addr in enumerate(self.arm_qpos_addrs):
            self.data.qpos[addr] = UR5E_HOME[i]
            self.data.ctrl[self.arm_actuator_ids[i]] = UR5E_HOME[i]

        # Open gripper
        self.data.ctrl[self.gripper_actuator_id] = 0.0

        # Randomly select target object and spawn all objects
        if self.domain_randomization:
            self.target_object = str(self.np_random.choice(OBJECT_NAMES))
            for name in OBJECT_NAMES:
                x = self.np_random.uniform(*SPAWN_X_RANGE)
                y = self.np_random.uniform(*SPAWN_Y_RANGE)
                addr = self.object_qpos_addrs[name]
                self.data.qpos[addr:addr+3] = [x, y, fruit_spec(name).spawn_z]
                self.data.qpos[addr+3:addr+7] = fruit_spec(name).spawn_quat_wxyz
                vel_addr = self.object_qvel_addrs[name]
                self.data.qvel[vel_addr:vel_addr+6] = 0.0
        else:
            self.target_object = OBJECT_NAMES[0]

        mujoco.mj_forward(self.model, self.data)
        self.sync_ag95_reference_sites()

        # Hold arm at home while objects settle onto table
        for _ in range(200):
            self.model.body_pos[base_id] = [0.0, 0.0, TABLE_Z]
            for i, addr in enumerate(self.arm_qpos_addrs):
                self.data.qpos[addr] = UR5E_HOME[i]
            for jid in self.arm_joint_ids:
                self.data.qvel[self.model.jnt_dofadr[jid]] = 0.0
            mujoco.mj_step(self.model, self.data)

        self.settle_ag95_gripper(0.0)

        self.steps = 0
        self.last_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.last_joint_delta = np.zeros(6, dtype=np.float32)
        self.prev_ee_pos = self._get_ee_pos()
        self.ee_vel_history.clear()

        obs = self._get_obs()
        info = {"target_object": self.target_object}
        return obs, info

    # ================================================================
    #  Step
    # ================================================================

    def step(self, action):
        """Execute one RL step.

        Args:
            action: [dx, dy, dz, gripper_cmd]

        Returns:
            obs, reward, terminated, truncated, info
        """
        self.last_action = np.asarray(action, dtype=np.float32)
        if self.control_mode == "smolvla_joint":
            joint_target, gripper_closedness = split_smolvla_action(self.last_action)
            joint_target = np.clip(joint_target, self.joint_ranges[:, 0],
                                   self.joint_ranges[:, 1])
            current_arm_q = np.asarray(
                [self.data.qpos[addr] for addr in self.arm_qpos_addrs], dtype=np.float32
            )
            self.last_joint_delta = joint_target - current_arm_q
            gripper_cmd = 255.0 * gripper_closedness
            # Use MuJoCo's joint position actuators, as the real robot does,
            # rather than directly teleporting qpos as the legacy mode did.
            for _ in range(self.steps_per_policy):
                for actuator_id, target in zip(self.arm_actuator_ids, joint_target):
                    self.data.ctrl[actuator_id] = target
                self.data.ctrl[self.gripper_actuator_id] = gripper_cmd
                mujoco.mj_step(self.model, self.data)
        else:
            delta_pos = self.last_action[:3]
            gripper_cmd = float(np.clip((self.last_action[3] + 1.0) / 2.0 * 255.0, 0, 255))
            dq = self._ik_delta_ee(delta_pos)
            current_arm_q = np.array([self.data.qpos[addr] for addr in self.arm_qpos_addrs])
            q_start = current_arm_q.copy()
            for step_i in range(self.steps_per_policy):
                alpha = (step_i + 1) / self.steps_per_policy
                interp_q = q_start + alpha * dq
                for i, addr in enumerate(self.arm_qpos_addrs):
                    self.data.qpos[addr] = interp_q[i]
                for jid in self.arm_joint_ids:
                    self.data.qvel[self.model.jnt_dofadr[jid]] = 0.0
                self.data.ctrl[self.gripper_actuator_id] = gripper_cmd
                mujoco.mj_step(self.model, self.data)

        self.sync_ag95_reference_sites()

        self.steps += 1

        obs = self._get_obs()
        reward = self._compute_reward() * self.reward_scale

        terminated = self._check_success()
        truncated = self.steps >= self.max_episode_steps

        info = {
            "target_object": self.target_object,
            "steps": self.steps,
            "gripper_cmd": gripper_cmd,
            "smolvla_state": self.get_smolvla_state(),
        }

        ee_pos = self._get_ee_pos()
        self.ee_vel_history.append(ee_pos)
        self.prev_ee_pos = ee_pos

        return obs, reward, terminated, truncated, info

    def _check_success(self):
        """Check if target object is successfully placed in bin."""
        addr = self.object_qpos_addrs[self.target_object]
        obj_pos = self.data.qpos[addr:addr+3]
        gripper_cmd = self.data.ctrl[self.gripper_actuator_id]

        dist_xy = np.linalg.norm(obj_pos[:2] - BIN_CENTER[:2])
        obj_in_bin = (dist_xy < 0.06 and
                      obj_pos[2] > TABLE_Z and
                      obj_pos[2] < BIN_CENTER[2] + 0.05)
        gripper_open = gripper_cmd < 30

        return obj_in_bin and gripper_open

    # ================================================================
    #  Rendering
    # ================================================================

    def render_camera(self, camera="wrist", *, include_depth=False,
                      width=640, height=480):
        """Render RGB, and optionally metric depth, from wrist or fixed camera.

        ``external`` uses the same ``external_rgb_camera`` calibration path as
        replay.  MuJoCo depth is in metres along the camera ray and is useful
        for simulation/RL; it does not make an RGB-only physical UVC camera
        produce a real depth stream.
        """
        camera_names = {
            "wrist": "d435i_rgb_camera",
            "external": "external_rgb_camera",
            "overview": "scene_overview",
        }
        try:
            camera_name = camera_names[camera]
        except KeyError as exc:
            raise ValueError(f"unknown camera {camera!r}; expected {tuple(camera_names)}") from exc
        self.model.vis.global_.offwidth = max(int(width), self.model.vis.global_.offwidth)
        self.model.vis.global_.offheight = max(int(height), self.model.vis.global_.offheight)
        with mujoco.Renderer(self.model, height, width) as renderer:
            renderer.update_scene(self.data, camera=camera_name)
            rgb = renderer.render()
            if not include_depth:
                return rgb
            renderer.enable_depth_rendering()
            depth_m = renderer.render()
        return {"rgb": rgb, "depth_m": depth_m}

    def render_external_rgbd(self, *, width=640, height=480):
        """Convenience entry point for the calibrated fixed-camera RGB-D pair."""
        return self.render_camera("external", include_depth=True,
                                  width=width, height=height)

    def render(self):
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(
                    self.model, self.data,
                    show_left_ui=False, show_right_ui=False,
                )
            self.viewer.sync()
        elif self.render_mode == "rgb_array":
            return self.render_camera("wrist")
        return None

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None


# ================================================================
#  Test / Demo
# ================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Pick-and-Place RL Environment Test")
    print("=" * 60)

    env = PickPlaceEnv(render_mode=None, domain_randomization=True)

    obs, info = env.reset()
    print(f"Observation dim: {obs.shape}")
    print(f"Action dim: {env.action_space.shape}")
    print(f"Target object: {info['target_object']}")
    print(f"Table z: {TABLE_Z}m, Objects: {OBJECT_NAMES}")
    print(f"Initial obs (first 10): {obs[:10]}")

    total_reward = 0.0
    for i in range(500):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if terminated:
            print(f"Step {i}: SUCCESS! Object placed in bin.")
            obs, info = env.reset()

        if truncated:
            print(f"Step {i}: Episode truncated.")
            obs, info = env.reset()

    print(f"Total reward over 500 steps: {total_reward:.2f}")
    print("Environment OK!")

    env.close()
