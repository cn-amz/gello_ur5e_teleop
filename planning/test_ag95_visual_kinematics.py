"""Regression checks for the visible AG95 assembly used by fruit planning."""

from __future__ import annotations

import numpy as np

from planning.pick_place_env import PickPlaceEnv


def _body_position_in_ag95_base(env: PickPlaceEnv, body_name: str) -> np.ndarray:
    base = env.data.body("ag95_base_link")
    body = env.data.body(body_name)
    return base.xmat.reshape(3, 3).T @ (body.xpos - base.xpos)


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


if __name__ == "__main__":
    test_visual_fingers_follow_gripper_command_symmetrically()
    print("Visual AG95 kinematics checks passed")
