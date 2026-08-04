"""Regression test for the shared MuJoCo TCP-height checker."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)
))))

from teleop.gello_teleop import GelloTeleop, UR5E_HOME
from teleop.real.fk import MujocoTcpHeightChecker


def test_extracted_checker_matches_existing_gello_height_at_home():
    teleop = GelloTeleop(target="sim")
    checker = MujocoTcpHeightChecker(teleop.model, teleop.joint_qpos_ids)
    assert abs(checker(UR5E_HOME) - teleop.tcp_height_for_joints(UR5E_HOME)) < 1e-9


if __name__ == "__main__":
    test_extracted_checker_matches_existing_gello_height_at_home()
    print("PASS shared TCP height checker")
