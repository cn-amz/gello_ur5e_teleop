"""
Gymnasium RL Environment: MuJoCo Desktop Pick-and-Place

UR5e + Robotiq 2F-85 + D435i on a large desk with 4 graspable objects.
Action space: delta end-effector position [dx, dy, dz] + gripper command.
Observation space: EE pose, gripper state, target object, distractor objects, bin.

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

# ── Paths ──────────────────────────────────────────────────────────
_SCENE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE_XML = os.path.join(_SCENE_DIR, "scenes", "scene_desktop_pick_place.xml")

# ── Constants ──────────────────────────────────────────────────────
OBJECT_NAMES = ["bottle", "cup"]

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

# 1.275m × 0.9m table: x in [-0.6375, 0.6375], y in [-0.9, 0.0]
# UR5e at [0,0,TABLE_Z] is at center of back edge (y=0), arm reaches -Y over table
SPAWN_X_RANGE = (-0.50, 0.50)
SPAWN_Y_RANGE = (-0.75, -0.15)
SPAWN_Z = TABLE_Z + 0.07   # mesh bottom clearance above table

# Bin location
BIN_CENTER = np.array([0.35, -0.70, TABLE_Z + 0.044])
BIN_HALF_SIZE = np.array([0.10, 0.08, 0.025])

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

    Observation (flat, 25 dims):
        [ee_pos(3), ee_quat(4), gripper_state(1),
         target_obj_pos(3), target_obj_vel(3),
         distractor_obj_pos(6),  # 2 nearest distractors
         bin_pos(3), bin_vec_ee(2)]  # bin direction from EE (xy)

    Action (4 dims):
        [dx, dy, dz, gripper_cmd]
        dx,dy,dz: end-effector delta position in world frame, [-0.05, 0.05] m
        gripper_cmd: normalized [-1, 1] → [0, 255] for gripper actuator
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self,
                 scene_xml=SCENE_XML,
                 render_mode=None,
                 max_episode_steps=DEFAULT_MAX_STEPS,
                 steps_per_policy=STEPS_PER_POLICY,
                 reward_scale=1.0,
                 domain_randomization=True):
        super().__init__()

        self.scene_xml = scene_xml
        self.max_episode_steps = max_episode_steps
        self.steps_per_policy = steps_per_policy
        self.reward_scale = reward_scale
        self.domain_randomization = domain_randomization

        # ── Load MuJoCo model ──────────────────────────────────
        self.model = mujoco.MjModel.from_xml_path(scene_xml)
        self.data = mujoco.MjData(self.model)

        # ── Move UR5e base onto table ─────────────────────────
        base_id = self.model.body("base").id
        self.model.body_pos[base_id] = [0.0, 0.0, TABLE_Z]

        # ── Re-parent gripper and D435i to wrist_3_link ───────
        w3_id = self.model.body("wrist_3_link").id
        gm_id = self.model.body("gripper_base_mount").id
        self.model.body_parentid[gm_id] = w3_id
        self.model.body_pos[gm_id] = [0.0, 0.1, 0.0]
        self.model.body_quat[gm_id] = [-1.0, 1.0, 0.0, 0.0]

        cam_id = self.model.body("d435i").id
        self.model.body_parentid[cam_id] = w3_id
        self.model.body_pos[cam_id] = [0.0, 0.13, 0.1]
        self.model.body_quat[cam_id] = [0.0, 0.0, 0.707107, 0.707107]

        # ── Index joints and actuators ─────────────────────────
        self.arm_joint_ids = []
        self.arm_qpos_addrs = []
        for name in UR5E_JOINT_NAMES:
            jid = self.model.joint(name).id
            self.arm_joint_ids.append(jid)
            self.arm_qpos_addrs.append(self.model.jnt_qposadr[jid])

        self.arm_actuator_ids = []
        for name in UR5E_ACTUATOR_NAMES:
            self.arm_actuator_ids.append(self.model.actuator(name).id)

        self.gripper_actuator_id = self.model.actuator(GRIPPER_ACTUATOR).id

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
        # [dx, dy, dz, gripper_cmd]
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
        self.last_action = np.zeros(4)
        self.prev_ee_pos = np.zeros(3)
        self.ee_vel_history = deque(maxlen=5)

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

        # Action regularization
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
            self.target_object = self.np_random.choice(OBJECT_NAMES)
            for name in OBJECT_NAMES:
                x = self.np_random.uniform(*SPAWN_X_RANGE)
                y = self.np_random.uniform(*SPAWN_Y_RANGE)
                addr = self.object_qpos_addrs[name]
                self.data.qpos[addr:addr+3] = [x, y, SPAWN_Z]
                self.data.qpos[addr+3:addr+7] = [1, 0, 0, 0]
                vel_addr = self.object_qvel_addrs[name]
                self.data.qvel[vel_addr:vel_addr+6] = 0.0
        else:
            self.target_object = OBJECT_NAMES[0]

        mujoco.mj_forward(self.model, self.data)

        # Hold arm at home while objects settle onto table
        for _ in range(200):
            self.model.body_pos[base_id] = [0.0, 0.0, TABLE_Z]
            for i, addr in enumerate(self.arm_qpos_addrs):
                self.data.qpos[addr] = UR5E_HOME[i]
            for jid in self.arm_joint_ids:
                self.data.qvel[self.model.jnt_dofadr[jid]] = 0.0
            mujoco.mj_step(self.model, self.data)

        self.steps = 0
        self.last_action = np.zeros(4)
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
        self.last_action = np.array(action, dtype=np.float64)

        # Decode action
        delta_pos = self.last_action[:3]
        gripper_cmd = float(np.clip((self.last_action[3] + 1.0) / 2.0 * 255.0, 0, 255))

        # IK solve: delta EE pos → delta joint angles
        dq = self._ik_delta_ee(delta_pos)

        # Apply as joint target via direct qpos (kinematic control)
        current_arm_q = np.array([self.data.qpos[addr] for addr in self.arm_qpos_addrs])
        q_start = current_arm_q.copy()
        for step_i in range(self.steps_per_policy):
            alpha = (step_i + 1) / self.steps_per_policy
            interp_q = q_start + alpha * dq
            for i, addr in enumerate(self.arm_qpos_addrs):
                self.data.qpos[addr] = interp_q[i]
            for jid in self.arm_joint_ids:
                dof_addr = self.model.jnt_dofadr[jid]
                self.data.qvel[dof_addr] = 0.0

            self.data.ctrl[self.gripper_actuator_id] = gripper_cmd
            mujoco.mj_step(self.model, self.data)

        self.steps += 1

        obs = self._get_obs()
        reward = self._compute_reward() * self.reward_scale

        terminated = self._check_success()
        truncated = self.steps >= self.max_episode_steps

        info = {
            "target_object": self.target_object,
            "steps": self.steps,
            "gripper_cmd": gripper_cmd,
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

    def render(self):
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(
                    self.model, self.data,
                    show_left_ui=False, show_right_ui=False,
                )
            self.viewer.sync()
        elif self.render_mode == "rgb_array":
            width, height = 640, 480
            self.model.vis.global_.offwidth = width
            self.model.vis.global_.offheight = height
            renderer = mujoco.Renderer(self.model, height, width)
            renderer.update_scene(self.data, camera="d435i_rgb_camera")
            return renderer.render()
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
