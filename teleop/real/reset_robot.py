"""Safely inspect or reset a UR5e to the paired GELLO HOME pose."""

import argparse
import time

import numpy as np

from teleop.gello_teleop import UR5E_HOME

from . import config
from .dh_gripper import DHGripper
from .ur5e_rtde import UR5eRTDE


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true",
                        help="actually move to HOME and then open the gripper")
    parser.add_argument("--robot-ip", default=None,
                        help="UR5e IP address (default: teleop config)")
    parser.add_argument("--speed", type=float, default=config.MOVEJ_SPEED)
    parser.add_argument("--acceleration", type=float,
                        default=config.MOVEJ_ACCELERATION)
    parser.add_argument("--settle", type=float, default=5.0,
                        help="maximum seconds to wait for the gripper")
    return parser.parse_args(argv)


def _print_plan(current_q, args):
    current_deg = np.degrees(current_q)
    target_deg = np.degrees(UR5E_HOME)
    max_delta = float(np.max(np.abs(target_deg - current_deg)))
    print("[Reset] current q (deg): " + " ".join(f"{v:7.2f}" for v in current_deg))
    print("[Reset] target  q (deg): " + " ".join(f"{v:7.2f}" for v in target_deg))
    print(f"[Reset] largest joint change: {max_delta:.1f}°")
    print(f"[Reset] gripper target: {config.GRIPPER_POS_MAX} (open)")
    if not args.execute:
        print("[Reset] PREVIEW ONLY — add --execute to move the arm and open the gripper")


def _wait_for_gripper_open(gripper, settle, sleep):
    deadline = time.monotonic() + max(0.0, settle)
    while True:
        position = gripper.get_position()
        status = gripper.get_grip_status()
        if position is not None and position >= config.GRIPPER_POS_MAX - 10:
            print(f"[Reset] gripper open: position={position} status={status}")
            return True
        if time.monotonic() >= deadline:
            print("[Reset] gripper did not report fully open "
                  f"within {settle:.1f}s (position={position}, status={status})")
            return False
        sleep(min(0.1, max(0.0, deadline - time.monotonic())))


def run_reset(args, robot_factory=UR5eRTDE, gripper_factory=DHGripper,
              sleep=None):
    """Execute the reset workflow; dependency injection keeps it offline-testable."""
    if sleep is None:
        sleep = time.sleep
    robot = robot_factory(ip=args.robot_ip or config.UR5E_IP,
                          dry_run=not args.execute)
    gripper = None
    try:
        robot.connect()
        _print_plan(np.asarray(robot.get_joint_positions(), dtype=np.float64), args)
        if not args.execute:
            return 0

        if not robot.move_to_joints(UR5E_HOME, args.speed, args.acceleration):
            print("[Reset] moveJ failed; gripper was not opened")
            return 1

        gripper = gripper_factory()
        gripper.connect()
        if not gripper.write_position_now(config.GRIPPER_POS_MAX):
            print("[Reset] gripper open command was not acknowledged")
            return 1
        if not _wait_for_gripper_open(gripper, args.settle, sleep):
            return 1
        print("[Reset] complete: arm at HOME, gripper open")
        return 0
    except KeyboardInterrupt:
        print("\n[Reset] interrupted")
        return 130
    finally:
        if gripper is not None:
            gripper.disconnect()
        robot.disconnect()


def main(argv=None):
    return run_reset(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
