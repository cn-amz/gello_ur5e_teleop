"""Numerical acceptance checks for the standalone AG95 linkage fixture."""

from __future__ import annotations

import numpy as np

from planning.ag95_outer_linkage_inspector import (
    JAW_THICKNESS,
    MAX_JAW_GAP,
    MIN_JAW_GAP,
    LINK_LENGTH,
    solve_pose,
    validate_pose,
)


def test_every_outer_link_has_two_fixed_pin_endpoints() -> None:
    for gap in (MIN_JAW_GAP, (MIN_JAW_GAP + MAX_JAW_GAP) / 2.0, MAX_JAW_GAP):
        pose = solve_pose(gap)
        validate_pose(pose)
        for side in ("left", "right"):
            for base_pin, finger_pin in zip(
                pose.base_pins[side], pose.finger_pins[side]
            ):
                assert np.isclose(np.linalg.norm(finger_pin - base_pin), LINK_LENGTH)


def test_jaw_plates_stay_parallel_and_the_requested_gap_is_preserved() -> None:
    for gap in (MIN_JAW_GAP, (MIN_JAW_GAP + MAX_JAW_GAP) / 2.0, MAX_JAW_GAP):
        pose = solve_pose(gap)
        left = pose.jaw_centres["left"]
        right = pose.jaw_centres["right"]
        assert np.allclose(left[1:], right[1:])
        assert np.isclose(left[0] - right[0], gap + JAW_THICKNESS)


if __name__ == "__main__":
    test_every_outer_link_has_two_fixed_pin_endpoints()
    test_jaw_plates_stay_parallel_and_the_requested_gap_is_preserved()
    print("Standalone AG95 outer-linkage fixture checks passed")
