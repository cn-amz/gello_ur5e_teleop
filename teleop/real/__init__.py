"""Real-hardware backends for GELLO teleoperation.

This package holds everything that talks to physical robots:

    config.py         real-hardware constants (IP, safety limits, gripper regs)
    safety.py         SafetyFilter — the only sanctioned path to a servoJ target
    ur5e_rtde.py      UR5e RTDE wrapper (connect gating, moveJ home, servoJ stream)
    dh_gripper.py     DH (Dahuan) AG-100 Modbus-RTU driver
    backends.py       SimBackend / RealBackend / MirrorBackend
    check_hardware.py read-only hardware diagnostics (no motion)

Tests, none of which need hardware:

    run_tests.py            runs all of the below (the L0 gate)
    test_backends.py        RealBackend.step against a fake robot
    test_engagement.py      the engagement state machine
    test_sim_regression.py  --target sim is bit-identical to before

Importing this package does NOT require rtde_control / pyserial to be
installed — the individual modules import their dependencies lazily so
that `--target sim` keeps working on a machine with no robot libraries.
"""
