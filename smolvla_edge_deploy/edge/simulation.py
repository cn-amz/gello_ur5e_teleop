"""MuJoCo adapters for running the deployed SmolVLA control loop offline.

This module deliberately reuses :class:`AutonomyController`'s observation,
inference, action-chunk scheduling and audit path.  Only the sources and
sinks change: RGB comes from the calibrated MuJoCo cameras and actions go to
``PickPlaceEnv`` instead of RTDE.  It is an integration/evaluation backend,
not a substitute for the physical ``SafetyFilter`` or hardware dry-run.
"""

from __future__ import annotations

import time

import numpy as np

from .autonomy_types import CameraFrame, Observation


class SimCameraPair:
    """Render a synchronized 640×480 RGB pair on each controller tick."""

    def __init__(
        self, environment, *, width=640, height=480, monotonic_ns=time.monotonic_ns
    ):
        self.environment = environment
        self.width = int(width)
        self.height = int(height)
        self.monotonic_ns = monotonic_ns

    def snapshot(self, state, now_ns):
        wrist = self.environment.render_camera(
            "wrist", width=self.width, height=self.height
        )
        wrist_captured_ns = self.monotonic_ns()
        external = self.environment.render_camera(
            "external", width=self.width, height=self.height
        )
        external_captured_ns = self.monotonic_ns()
        wrist = np.ascontiguousarray(np.asarray(wrist, dtype=np.uint8))
        external = np.ascontiguousarray(np.asarray(external, dtype=np.uint8))
        expected = (self.height, self.width, 3)
        if wrist.shape != expected or external.shape != expected:
            raise RuntimeError(
                "MuJoCo cameras must render RGB frames with shape "
                f"{expected}; got wrist={wrist.shape}, external={external.shape}"
            )
        return Observation(
            CameraFrame(wrist, int(wrist_captured_ns)),
            CameraFrame(external, int(external_captured_ns)),
            np.asarray(state, dtype=np.float32).copy(),
            int(external_captured_ns),
        )


class SimulationBackend:
    """Minimal controller backend that advances ``PickPlaceEnv`` in MuJoCo."""

    name = "simulation"
    is_real = False

    def __init__(self, environment, *, seed=None):
        self.environment = environment
        self.seed = seed
        self.last_info = None
        self.terminated = False
        self.truncated = False

    def connect(self):
        self.environment.reset(seed=self.seed)
        return True

    def get_current_joints(self):
        state = np.asarray(self.environment.get_smolvla_state(), dtype=np.float32)
        if state.shape != (7,) or not np.all(np.isfinite(state)):
            raise RuntimeError("MuJoCo environment returned invalid SmolVLA state")
        return state[:6].copy()

    def engage(self, _q):
        return None

    def disengage(self):
        """Match the controller lifecycle; MuJoCo has no RTDE servo to stop."""
        return None

    def start_loop(self):
        return None

    def step(self, joint_target, gripper_ctrl):
        from teleop.real.backends import BackendStepResult

        joints = np.asarray(joint_target, dtype=np.float32)
        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            return BackendStepResult(False, "invalid simulated joint target")
        if gripper_ctrl is None:
            # Controller holds intentionally carry no gripper command.  Keep
            # the simulated mechanism at its measured policy-state value
            # instead of silently opening it while inference is pending.
            closedness = float(self.environment.get_smolvla_state()[6])
        else:
            closedness = float(np.clip(float(gripper_ctrl) / 255.0, 0.0, 1.0))
        action = self.environment.make_smolvla_action(joints, closedness)
        _, _, self.terminated, self.truncated, self.last_info = self.environment.step(action)
        return BackendStepResult(
            True,
            "ok",
            gripper_applied=gripper_ctrl is not None,
            gripper_applied_ctrl=None if gripper_ctrl is None else closedness * 255.0,
            filtered_joint_target=np.asarray(action[:6], dtype=np.float64),
        )

    def hold(self, q, gripper_ctrl=None):
        # A hold still advances physics, so falling objects and contacts remain
        # meaningful while inference is pending.
        self.step(q, gripper_ctrl)
        return True

    def close(self):
        self.environment.close()


def build_simulation(*, domain_randomization=False, seed=None):
    """Create one 7-D MuJoCo environment and its controller adapters."""
    from planning.pick_place_env import PickPlaceEnv

    environment = PickPlaceEnv(
        render_mode=None,
        control_mode="smolvla_joint",
        domain_randomization=bool(domain_randomization),
        # At the deployed 50 Hz rate, each controller tick represents 20 ms.
        # MuJoCo's model timestep is 2 ms, hence ten physics substeps.
        steps_per_policy=10,
    )
    return SimulationBackend(environment, seed=seed), SimCameraPair(environment)
