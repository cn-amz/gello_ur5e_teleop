"""Regression checks for the visible AG95 assembly used by fruit planning."""

from __future__ import annotations

import numpy as np

from planning.pick_place_env import PickPlaceEnv


def _body_position_in_ag95_base(env: PickPlaceEnv, body_name: str) -> np.ndarray:
    base = env.data.body("ag95_base_link")
    body = env.data.body(body_name)
    return base.xmat.reshape(3, 3).T @ (body.xpos - base.xpos)


def _site_position_in_ag95_base(env: PickPlaceEnv, site_name: str) -> np.ndarray:
    base = env.data.body("ag95_base_link")
    site = env.data.site(site_name)
    return base.xmat.reshape(3, 3).T @ (site.xpos - base.xpos)


def test_visual_fingers_follow_gripper_command_symmetrically() -> None:
    env = PickPlaceEnv(domain_randomization=False, control_mode="cartesian_delta")
    try:
        env.reset(seed=0)
        env.settle_ag95_gripper(0.0)
        open_right = _body_position_in_ag95_base(env, "ag95_right_distal")
        open_left = _body_position_in_ag95_base(env, "ag95_left_distal")

        env.settle_ag95_gripper(255.0)
        closed_right = _body_position_in_ag95_base(env, "ag95_right_distal")
        closed_left = _body_position_in_ag95_base(env, "ag95_left_distal")

        # Closing must move both fingertip meshes toward the centreline.
        assert abs(closed_right[0]) < abs(open_right[0]) - 0.02
        assert abs(closed_left[0]) < abs(open_left[0]) - 0.02
        # The two visual fingers must remain mirrored about AG95's centreline.
        assert np.allclose(closed_right[0], -closed_left[0], atol=1e-4)
        assert np.allclose(closed_right[1:], closed_left[1:], atol=1e-4)
    finally:
        env.close()


def test_outer_linkage_is_closed_and_pads_stay_parallel() -> None:
    """The outer rod must remain attached to its distal-finger pin.

    A prior model made the rod only a child of the crank.  It looked plausible
    when open, but its second pivot was missing, so the distal fingers did not
    constitute a four-bar mechanism while closing.
    """
    env = PickPlaceEnv(domain_randomization=False, control_mode="cartesian_delta")
    try:
        env.reset(seed=0)
        for command in (0.0, 127.5, 255.0):
            env.settle_ag95_gripper(command)
            for side in ("right", "left"):
                rod_pin = _site_position_in_ag95_base(env, f"ag95_{side}_rod_pin")
                finger_pin = _site_position_in_ag95_base(env, f"ag95_{side}_finger_pin")
                assert np.linalg.norm(rod_pin - finger_pin) < 1e-6

            # Both distal links must have the same pitch magnitude under the
            # symmetric command.  The left branch is a mirror, so its world
            # z-axis has the opposite x component rather than being equal.
            right_axis = env.data.body("ag95_right_distal").xmat.reshape(3, 3)[:, 2]
            left_axis = env.data.body("ag95_left_distal").xmat.reshape(3, 3)[:, 2]
            assert np.allclose(right_axis[0], -left_axis[0], atol=1e-5)
            assert np.allclose(right_axis[1:], left_axis[1:], atol=1e-5)
    finally:
        env.close()


if __name__ == "__main__":
    test_visual_fingers_follow_gripper_command_symmetrically()
    test_outer_linkage_is_closed_and_pads_stay_parallel()
    print("Visual AG95 kinematics checks passed")
