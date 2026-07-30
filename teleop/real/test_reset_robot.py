"""Offline contracts for the explicit UR5e HOME reset command."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from teleop.gello_teleop import UR5E_HOME
from teleop.real import reset_robot
from teleop.real import run_tests


class FakeRobot:
    def __init__(self, move_ok=True, **kwargs):
        self.kwargs = kwargs
        self.move_ok = move_ok
        self.connected = False
        self.disconnected = False
        self.moves = []

    def connect(self):
        self.connected = True

    def get_joint_positions(self):
        return UR5E_HOME + np.radians([2, -1, 0, 0, 0, 0])

    def move_to_joints(self, q, speed, acceleration):
        self.moves.append((np.asarray(q).copy(), speed, acceleration))
        return self.move_ok

    def disconnect(self):
        self.disconnected = True


class FailIfConstructed:
    def __init__(self):
        raise AssertionError("preview mode must not construct a gripper")


class FakeGripper:
    def __init__(self, position=1000, status=1, write_ok=True):
        self.position = position
        self.status = status
        self.write_ok = write_ok
        self.connected = False
        self.disconnected = False
        self.writes = []

    def connect(self):
        self.connected = True

    def write_position_now(self, position):
        self.writes.append(position)
        return self.write_ok

    def get_position(self):
        return self.position

    def get_grip_status(self):
        return self.status

    def disconnect(self):
        self.disconnected = True


def test_preview_only_reads_robot_and_never_opens_gripper():
    args = reset_robot.parse_args([])
    robot = FakeRobot()
    code = reset_robot.run_reset(
        args,
        robot_factory=lambda **_: robot,
        gripper_factory=FailIfConstructed,
        sleep=lambda _: None,
    )
    assert code == 0
    assert robot.connected is True
    assert robot.moves == []
    assert robot.disconnected is True


def test_execute_moves_home_then_opens_gripper():
    args = reset_robot.parse_args(["--execute", "--settle", "0"])
    robot, gripper = FakeRobot(move_ok=True), FakeGripper(position=1000)
    code = reset_robot.run_reset(
        args,
        robot_factory=lambda **_: robot,
        gripper_factory=lambda: gripper,
        sleep=lambda _: None,
    )
    assert code == 0
    assert np.allclose(robot.moves[0][0], UR5E_HOME)
    assert gripper.writes == [1000]
    assert robot.disconnected and gripper.disconnected


def test_failed_move_never_constructs_or_opens_gripper():
    args = reset_robot.parse_args(["--execute"])
    robot = FakeRobot(move_ok=False)
    code = reset_robot.run_reset(
        args,
        robot_factory=lambda **_: robot,
        gripper_factory=FailIfConstructed,
        sleep=lambda _: None,
    )
    assert code == 1
    assert robot.disconnected


def test_gripper_timeout_returns_failure_and_releases_both():
    args = reset_robot.parse_args(["--execute", "--settle", "0"])
    robot, gripper = FakeRobot(move_ok=True), FakeGripper(position=0, status=0)
    code = reset_robot.run_reset(
        args,
        robot_factory=lambda **_: robot,
        gripper_factory=lambda: gripper,
        sleep=lambda _: None,
    )
    assert code == 1
    assert robot.disconnected and gripper.disconnected


def test_l0_runner_registers_reset_suite():
    assert ("reset command (offline)", ["test_reset_robot.py"]) in run_tests.SUITES


def main():
    test_preview_only_reads_robot_and_never_opens_gripper()
    print("PASS preview is read-only and does not construct a gripper")
    test_execute_moves_home_then_opens_gripper()
    print("PASS execute moves HOME then opens the gripper")
    test_failed_move_never_constructs_or_opens_gripper()
    print("PASS failed move never constructs a gripper")
    test_gripper_timeout_returns_failure_and_releases_both()
    print("PASS gripper timeout releases both connections")
    test_l0_runner_registers_reset_suite()
    print("PASS L0 runner registers the reset suite")


if __name__ == "__main__":
    main()
