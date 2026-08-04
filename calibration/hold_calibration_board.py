"""Close the real DH gripper on a calibration board with explicit parameters.

Examples:
    # Preview only: no serial connection and no finger motion.
    python calibration/hold_calibration_board.py --position 0 --force 20 --speed 10

    # Execute a slow, low-force close after the board is placed between fingers.
    python calibration/hold_calibration_board.py --execute --position 0 --force 20 --speed 10

    # Release the board after supporting it by hand.
    python calibration/hold_calibration_board.py --execute --open --speed 10

DH positions use 0=closed and 1000=open.  This command never moves the UR5e.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Sequence


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from teleop.real import config


CLOSED_POSITION = config.GRIPPER_POS_MIN
OPEN_POSITION = config.GRIPPER_POS_MAX


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the explicit, bounded board-holding command."""
    parser = argparse.ArgumentParser(
        description="Slowly close the DH gripper on a calibration board",
    )
    position_group = parser.add_mutually_exclusive_group()
    position_group.add_argument("--position", type=int,
                                help="DH target: 0=closed, 1000=open (default: 0)")
    position_group.add_argument("--open", action="store_true",
                                help="open fully (equivalent to --position 1000)")
    parser.add_argument("--force", type=int, default=20,
                        help="grip force percent, 20-100 (default: 20)")
    parser.add_argument("--speed", type=int, default=10,
                        help="motion speed percent, 1-100 (default: 10)")
    parser.add_argument("--settle", type=float, default=10.0,
                        help="maximum seconds to wait for final grip status (default: 10)")
    parser.add_argument("--port", default=config.GRIPPER_PORT,
                        help=f"serial port (default: {config.GRIPPER_PORT})")
    parser.add_argument("--execute", action="store_true",
                        help="actually write force, speed, and position")
    parser.add_argument("--dry-run", action="store_true",
                        help="print parameters and exit without opening the port")
    parser.add_argument("--initialize", action="store_true",
                        help="allow initialization sweep if not initialized; clear fingers first")
    args = parser.parse_args(argv)
    if args.open:
        args.position = OPEN_POSITION
    elif args.position is None:
        args.position = CLOSED_POSITION
    if not 0 <= args.position <= 1000:
        parser.error("--position must be in [0, 1000]")
    if not 20 <= args.force <= 100:
        parser.error("--force must be in [20, 100]")
    if not 1 <= args.speed <= 100:
        parser.error("--speed must be in [1, 100]")
    if args.settle < 0:
        parser.error("--settle must be non-negative")
    if args.dry_run and args.execute:
        parser.error("use either --dry-run or --execute, not both")
    return args


def wait_for_terminal_grip_status(
    gripper, *, timeout: float, interval: float = 0.1, sleep=time.sleep,
) -> int | None:
    """Poll until the controller reports at-target, gripping, or dropped."""
    deadline = time.monotonic() + timeout
    status = gripper.get_grip_status()
    while status == 0 and time.monotonic() < deadline:
        sleep(interval)
        status = gripper.get_grip_status()
    return status


def main(argv: Sequence[str] | None = None) -> int:
    """Preview or execute one bounded gripper command without moving the arm."""
    args = parse_args(argv)
    print("[Board hold] port=%s position=%d force=%d%% speed=%d%% settle=%.1fs" % (
        args.port, args.position, args.force, args.speed, args.settle,
    ))
    if args.dry_run or not args.execute:
        print("[Board hold] Dry run: no serial port opened and no finger motion.")
        print("[Board hold] Add --execute only after the board is between the fingers.")
        return 0

    from teleop.real.dh_gripper import DHGripper

    gripper = DHGripper(port=args.port)
    try:
        # configure=False prevents connection itself from writing registers.
        gripper.connect(
            initialize=args.initialize,
            wait_for_init=True,
            configure=False,
        )
        status = gripper.read_register(config.REG_INIT_STATUS)
        if status != 1:
            print("[Board hold] Refused: gripper is not initialized.", file=sys.stderr)
            print("[Board hold] Remove the board, then rerun with --initialize.",
                  file=sys.stderr)
            return 2
        if not gripper.set_force(args.force) or not gripper.set_speed(args.speed):
            print("[Board hold] Refused: force/speed command was not acknowledged.",
                  file=sys.stderr)
            return 1
        if not gripper.write_position_now(args.position):
            print("[Board hold] Position command was not acknowledged.", file=sys.stderr)
            return 1
        grip_status = wait_for_terminal_grip_status(
            gripper, timeout=args.settle,
        )
        print("[Board hold] position_feedback=%s grip_status=%s "
              "(0=moving, 1=at target, 2=gripping, 3=dropped)" % (
                  gripper.get_position(), grip_status,
              ))
        if grip_status == 0:
            print("[Board hold] Timed out before a terminal status; the position "
                  "command was acknowledged, but verify the physical grip.",
                  file=sys.stderr)
        if grip_status == 3:
            print("[Board hold] Controller reports dropped object.", file=sys.stderr)
            return 2
        return 0
    except (ConnectionError, ImportError) as exc:
        print(f"[Board hold] Failed: {exc}", file=sys.stderr)
        return 1
    finally:
        gripper.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
