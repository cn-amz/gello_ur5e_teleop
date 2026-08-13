"""Regression checks for the closed-link AG95 used by fruit planning."""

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


def test_closed_four_bar_moves_jaws_symmetrically() -> None:
    env = PickPlaceEnv(domain_randomization=False, control_mode="cartesian_delta")
    try:
        env.reset(seed=0)
        env.settle_ag95_gripper(0.0)
        open_right = _site_position_in_ag95_base(env, "ag95_right_tip")
        open_left = _site_position_in_ag95_base(env, "ag95_left_tip")

        env.settle_ag95_gripper(255.0)
        closed_right = _site_position_in_ag95_base(env, "ag95_right_tip")
        closed_left = _site_position_in_ag95_base(env, "ag95_left_tip")

        # Closing must move both physical pad centres toward the centreline.
        assert abs(closed_right[0]) < abs(open_right[0]) - 0.02
        assert abs(closed_left[0]) < abs(open_left[0]) - 0.02
        # The two visual fingers must remain mirrored about AG95's centreline.
        assert np.allclose(closed_right[0], -closed_left[0], atol=1e-4)
        assert np.allclose(closed_right[1:], closed_left[1:], atol=1e-4)
    finally:
        env.close()


def test_outermost_pin_closes_each_four_bar_and_jaws_remain_mirrored() -> None:
    """Every outermost link must be fixed by both of its physical pins."""
    env = PickPlaceEnv(domain_randomization=False, control_mode="cartesian_delta")
    try:
        env.reset(seed=0)
        for command in (0.0, 127.5, 255.0):
            env.settle_ag95_gripper(command)
            for side in ("right", "left"):
                rod_pin = _site_position_in_ag95_base(
                    env, f"ag95_{side}_rod_outer_pin"
                )
                finger_pin = _site_position_in_ag95_base(
                    env, f"ag95_{side}_finger_outer_pin"
                )
                assert np.linalg.norm(rod_pin - finger_pin) < 1e-6

            # The mirrored branches must retain the same height and a
            # symmetric jaw aperture.  The exact pad pitch is intentionally
            # determined by the four-bar FK, not copied from the drive joint.
            right_tip = _site_position_in_ag95_base(env, "ag95_right_tip")
            left_tip = _site_position_in_ag95_base(env, "ag95_left_tip")
            assert np.allclose(right_tip[1:], left_tip[1:], atol=1e-5)
    finally:
        env.close()


if __name__ == "__main__":
    test_closed_four_bar_moves_jaws_symmetrically()
    test_outermost_pin_closes_each_four_bar_and_jaws_remain_mirrored()
    print("Closed-four-bar AG95 kinematics checks passed")
