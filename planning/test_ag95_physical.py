"""Regression checks for the physical AG95 used by fruit planning.

Run directly with the lightweight GraspNet environment; pytest is deliberately
not required by the runtime environment.
"""

from __future__ import annotations

import mujoco
import numpy as np

from planning.ag95_physical import jaw_gap
from planning.pick_place_env import PickPlaceEnv


def _joint_position(env: PickPlaceEnv, name: str) -> float:
    return float(env.data.qpos[int(env.model.joint(name).qposadr)])


def test_vendor_rpy_is_fixed_axis_xyz_and_pad_tcp_tracks_motion() -> None:
    env = PickPlaceEnv(domain_randomization=False, control_mode="cartesian_delta")
    env.reset(seed=0)

    open_gap = jaw_gap(env.model, env.data)
    open_q = _joint_position(env, "ag95_left_outer_knuckle_joint")
    assert open_gap > 0.10
    assert open_q < 0.02

    # A correct XYZ interpretation makes the two vendor pads mirror about the
    # base X=0 plane.  Intrinsic xyz incorrectly twists the right branch.
    base = env.data.body("ag95_base_link")
    local_left = base.xmat.reshape(3, 3).T @ (
        env.data.site("ag95_left_tip").xpos - base.xpos
    )
    local_right = base.xmat.reshape(3, 3).T @ (
        env.data.site("ag95_right_tip").xpos - base.xpos
    )
    assert np.allclose(local_left[0], -local_right[0], atol=2e-4)
    assert np.allclose(local_left[1:], local_right[1:], atol=2e-4)

    env.settle_ag95_gripper(255.0)
    closed_gap = jaw_gap(env.model, env.data)
    closed_q = _joint_position(env, "ag95_left_outer_knuckle_joint")
    assert closed_q > 0.90
    assert closed_gap < 0.02
    assert closed_gap < open_gap

    left = env.data.site("ag95_left_tip").xpos
    right = env.data.site("ag95_right_tip").xpos
    physical_midpoint = (left + right) * 0.5
    assert np.allclose(env.gripper_pinch_position(), physical_midpoint, atol=1e-7)
    assert np.allclose(env.data.site("gripper_pinch").xpos, physical_midpoint, atol=1e-5)


if __name__ == "__main__":
    test_vendor_rpy_is_fixed_axis_xyz_and_pad_tcp_tracks_motion()
    print("Physical AG95 checks passed")
