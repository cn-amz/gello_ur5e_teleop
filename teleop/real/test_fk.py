"""Regression test for the shared MuJoCo TCP-height checker."""

import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)
))))

from teleop.gello_teleop import GelloTeleop, UR5E_HOME
from teleop.real.fk import MujocoTcpHeightChecker, MujocoTcpPositionChecker


def test_extracted_checker_matches_existing_gello_height_at_home():
    teleop = GelloTeleop(target="sim")
    checker = MujocoTcpHeightChecker(teleop.model, teleop.joint_qpos_ids)
    assert abs(checker(UR5E_HOME) - teleop.tcp_height_for_joints(UR5E_HOME)) < 1e-9


def test_position_checker_returns_base_link_tcp_and_matches_height():
    teleop = GelloTeleop(target="sim")
    position = MujocoTcpPositionChecker(teleop.model, teleop.joint_qpos_ids)
    height = MujocoTcpHeightChecker(teleop.model, teleop.joint_qpos_ids)
    q = np.asarray(UR5E_HOME, dtype=np.float64)

    xyz = position(q)
    assert xyz.shape == (3,)
    assert np.all(np.isfinite(xyz))
    assert abs(xyz[2] - height(q)) < 1e-9
    scratch = mujoco.MjData(teleop.model)
    scratch.qpos[teleop.joint_qpos_ids] = q
    mujoco.mj_kinematics(teleop.model, scratch)
    base_id = teleop.model.body("base").id
    tcp_id = teleop.model.site("gripper_pinch").id
    in_menagerie_base = (
        scratch.xmat[base_id].reshape(3, 3).T
        @ (scratch.site_xpos[tcp_id] - scratch.xpos[base_id])
    )
    assert np.allclose(
        xyz,
        [-in_menagerie_base[0], -in_menagerie_base[1], in_menagerie_base[2]],
    )
    xyz[:] = 0.0
    assert not np.allclose(position(q), 0.0)


if __name__ == "__main__":
    test_extracted_checker_matches_existing_gello_height_at_home()
    test_position_checker_returns_base_link_tcp_and_matches_height()
    print("PASS shared TCP height checker")
