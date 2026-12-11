"""Hardware-free contract checks for the planning ↔ SmolVLA boundary."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

try:
    from planning.fruit_task import (
        A4_HALF_SIZE_XY,
        BANANA_A4_CENTER_XY,
        BANANA_SPAWN_X_RANGE,
        BANANA_SPAWN_Y_RANGE,
        FRUIT_NAMES,
        TARGET_BIN_CENTER_XY,
        TARGET_BIN_INNER_HALF_SIZE_XY,
    )
except ModuleNotFoundError:  # direct execution from planning/
    from fruit_task import (
        A4_HALF_SIZE_XY,
        BANANA_A4_CENTER_XY,
        BANANA_SPAWN_X_RANGE,
        BANANA_SPAWN_Y_RANGE,
        FRUIT_NAMES,
        TARGET_BIN_CENTER_XY,
        TARGET_BIN_INNER_HALF_SIZE_XY,
    )

try:
    from planning.smolvla_contract import (
        ACTION_DIM,
        MAX_JOINT_RESIDUAL_RAD,
        add_bounded_residual,
        closedness_to_ctrl_255,
        ctrl_255_to_closedness,
        make_action,
        make_state,
        split_action,
    )
except ModuleNotFoundError:  # direct execution from planning/
    from smolvla_contract import (
        ACTION_DIM,
        MAX_JOINT_RESIDUAL_RAD,
        add_bounded_residual,
        closedness_to_ctrl_255,
        ctrl_255_to_closedness,
        make_action,
        make_state,
        split_action,
    )


def test_state_and_action_are_exactly_seven_dimensional():
    q = np.arange(6, dtype=np.float32)
    state = make_state(q, 0.25)
    action = make_action(q + 0.1, 1.0)
    assert state.shape == (ACTION_DIM,)
    assert action.shape == (ACTION_DIM,)
    np.testing.assert_allclose(state[:6], q)
    np.testing.assert_allclose(action[:6], q + 0.1)


def test_gripper_conversion_matches_smolvla_convention():
    assert ctrl_255_to_closedness(0.0) == 0.0
    assert ctrl_255_to_closedness(255.0) == 1.0
    assert closedness_to_ctrl_255(0.0) == 0.0
    assert closedness_to_ctrl_255(1.0) == 255.0


def test_residual_is_bounded_before_becoming_an_absolute_action():
    reference = make_action(np.zeros(6, dtype=np.float32), 0.5)
    action = add_bounded_residual(reference, np.full(7, 10.0, dtype=np.float32))
    q, gripper = split_action(action)
    np.testing.assert_allclose(q, MAX_JOINT_RESIDUAL_RAD)
    assert gripper == 0.75


def test_single_banana_a4_layout_is_mirrored_across_robot_centerline():
    assert FRUIT_NAMES == ("banana",)
    assert BANANA_SPAWN_X_RANGE == (
        BANANA_A4_CENTER_XY[0] - A4_HALF_SIZE_XY[0],
        BANANA_A4_CENTER_XY[0] + A4_HALF_SIZE_XY[0],
    )
    assert BANANA_SPAWN_Y_RANGE == (
        BANANA_A4_CENTER_XY[1] - A4_HALF_SIZE_XY[1],
        BANANA_A4_CENTER_XY[1] + A4_HALF_SIZE_XY[1],
    )
    assert TARGET_BIN_CENTER_XY == (-BANANA_A4_CENTER_XY[0], BANANA_A4_CENTER_XY[1])
    assert TARGET_BIN_INNER_HALF_SIZE_XY == A4_HALF_SIZE_XY


def test_banana_collision_covers_each_visible_capsule():
    """The simulated fruit may not be visible where the gripper passes through it."""
    scene_path = Path(__file__).resolve().parents[1] / "scenes" / "scene_desktop_fruit_pick_place.xml"
    root = ET.parse(scene_path).getroot()
    geoms = {geom.attrib["name"]: geom for geom in root.findall(".//geom")}

    for name in ("banana_left", "banana_middle", "banana_right"):
        assert geoms[name].attrib.get("contype", "1") != "0"
        assert geoms[name].attrib.get("conaffinity", "1") != "0"

    # Keep the long-standing invisible centre anchor for state/reward code,
    # but do not let it duplicate the middle capsule's contact force.
    assert geoms["banana_collision"].attrib["contype"] == "0"
    assert geoms["banana_collision"].attrib["conaffinity"] == "0"


if __name__ == "__main__":
    test_state_and_action_are_exactly_seven_dimensional()
    test_gripper_conversion_matches_smolvla_convention()
    test_residual_is_bounded_before_becoming_an_absolute_action()
    test_single_banana_a4_layout_is_mirrored_across_robot_centerline()
    test_banana_collision_covers_each_visible_capsule()
    print("SmolVLA planning contract: PASS")
