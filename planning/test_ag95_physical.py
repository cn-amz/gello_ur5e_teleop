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


def test_inner_limiting_links_close_the_loop_and_pads_remain_parallel() -> None:
    """Both missing inner links must stay pinned to their finger bodies."""
    env = PickPlaceEnv(domain_randomization=False, control_mode="cartesian_delta")
    try:
        env.reset(seed=0)
        for name in (
            "ag95_left_inner_link_closure",
            "ag95_right_inner_link_closure",
        ):
            assert env.model.equality(name).id >= 0

        for ctrl in (0.0, 63.75, 127.5, 191.25, 255.0):
            env.settle_ag95_gripper(ctrl)
            for side in ("left", "right"):
                inner_pin = env.data.site(f"ag95_{side}_inner_pin").xpos
                finger_pin = env.data.site(f"ag95_{side}_finger_inner_pin").xpos
                assert np.linalg.norm(inner_pin - finger_pin) < 1e-7

            left_frame = env.data.body("ag95_left_finger_pad").xmat.reshape(3, 3)
            right_frame = env.data.body("ag95_right_finger_pad").xmat.reshape(3, 3)
            # The right branch is mirrored by 180 degrees about tool-forward:
            # inward face normals are opposite; pad vertical axes are equal.
            assert np.allclose(left_frame[:, 0], -right_frame[:, 0], atol=1e-7)
            assert np.allclose(left_frame[:, 2], right_frame[:, 2], atol=1e-7)
    finally:
        env.close()


def test_vendor_visual_meshes_are_visible() -> None:
    """The viewer must render every AG95 link, not only collision pads."""
    env = PickPlaceEnv(domain_randomization=False, control_mode="cartesian_delta")
    try:
        for name in (
            "ag95_base_visual", "ag95_body_visual",
            "ag95_left_outer_visual", "ag95_left_inner_visual",
            "ag95_left_finger_visual", "ag95_left_pad_visual",
            "ag95_right_outer_visual", "ag95_right_inner_visual",
            "ag95_right_finger_visual", "ag95_right_pad_visual",
        ):
            geom_id = env.model.geom(name).id
            assert env.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH
            assert env.model.geom_group[geom_id] == 2
            assert env.model.geom_rgba[geom_id, 3] == 1.0
            assert env.model.geom_dataid[geom_id] >= 0
    finally:
        env.close()


if __name__ == "__main__":
    test_vendor_rpy_is_fixed_axis_xyz_and_pad_tcp_tracks_motion()
    test_inner_limiting_links_close_the_loop_and_pads_remain_parallel()
    test_vendor_visual_meshes_are_visible()
    print("Physical AG95 checks passed")
