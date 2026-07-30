"""Run every real-hardware test that needs no hardware.

    python teleop/real/run_tests.py

This is the L0 gate from the migration plan: it must pass before any session
that can command a physical robot. Nothing here opens a serial port or a
socket — the robot, the GELLO arm and the gripper are all stubbed.

    safety.py --selftest       the filter's 11 property groups
    dh_gripper.py --selftest   CRC, register framing, ctrl conversion
    test_backends.py           RealBackend.step end to end
    test_engagement.py         the engagement state machine
    test_sim_regression.py     --target sim is bit-identical to before
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

SUITES = [
    ("data recorder (offline)", ["../../data_collection/test_recorder.py"]),
    ("safety filter", ["safety.py", "--selftest"]),
    ("DH gripper (offline)", ["dh_gripper.py", "--selftest", "--offline-only"]),
    ("reset command (offline)", ["test_reset_robot.py"]),
    ("real backends", ["test_backends.py"]),
    ("engagement rules", ["test_engagement.py"]),
    ("sim regression", ["test_sim_regression.py"]),
]


def check_env():
    """Fail loudly on the wrong interpreter instead of blaming the tests.

    Running this with a python that lacks mujoco makes two suites die on
    ModuleNotFoundError, which reads exactly like a safety regression. The
    difference matters here: "you're in the wrong env" and "the safety filter
    is broken" call for opposite reactions.
    """
    missing = []
    for mod in ("numpy", "mujoco"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print(f"{'=' * 66}")
        print(f"  Wrong environment: cannot import {', '.join(missing)}")
        print(f"  interpreter: {sys.executable}")
        print("  remedy: conda activate smolvla_ur5e")
        print("  (Tests were NOT run — this is not a test failure.)")
        print(f"{'=' * 66}")
        return False
    return True


def main():
    if not check_env():
        return 2

    results = []
    for label, argv in SUITES:
        print(f"\n{'=' * 66}\n  {label}\n{'=' * 66}")
        proc = subprocess.run([sys.executable, os.path.join(HERE, argv[0])]
                              + argv[1:])
        results.append((label, proc.returncode == 0))

    print(f"\n{'=' * 66}")
    for label, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    failed = [l for l, ok in results if not ok]
    print(f"{'=' * 66}")
    if failed:
        print(f"  {len(failed)} suite(s) failed: {', '.join(failed)}")
        print("  Do NOT run --target real or --target mirror until these pass.")
        return 1
    print("  All suites passed. Next: python -m teleop.real.check_hardware")
    return 0


if __name__ == "__main__":
    sys.exit(main())
