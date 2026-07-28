"""Simulation regression: the --target sim path must be unchanged.

The backend refactor moved the joint mapping and the engagement logic into
methods, so this asserts the sim behaviour is not merely similar but
identical — the mapping is recomputed here from the original inline
algorithm and compared bit-for-bit.

    python teleop/real/test_sim_regression.py

Requires MuJoCo. Needs no GELLO arm, no robot, and no gripper.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from teleop.gello_teleop import (GelloTeleop, UR5E_HOME, JOINT_OFFSETS,
                                 JOINT_SCALES, SMOOTH_ALPHA, ENGAGE_THRESHOLD,
                                 ENGAGE_RAMP_TIME, GRIPPER_J6_OPEN_DEG,
                                 GRIPPER_J6_CLOSED_DEG)
fails=0
def check(l,c,d=""):
    global fails
    print(("  [ok]   " if c else "  [FAIL] ")+l+(f" — {d}" if d else "")); fails += 0 if c else 1

print("[1] sim constants unchanged")
check("UR5E_HOME", np.allclose(np.degrees(UR5E_HOME), [-90,-90,-90,-90,90,0]),
      str(np.degrees(UR5E_HOME)))
check("SMOOTH_ALPHA == 0.03", SMOOTH_ALPHA == 0.03)
check("ENGAGE_THRESHOLD == 0.30", ENGAGE_THRESHOLD == 0.30)
check("ENGAGE_RAMP_TIME == 1.0", ENGAGE_RAMP_TIME == 1.0)
check("gripper endpoints", (GRIPPER_J6_OPEN_DEG, GRIPPER_J6_CLOSED_DEG) == (27.9, -34.9))
check("JOINT_OFFSETS in pi units",
      np.allclose(np.degrees(JOINT_OFFSETS), [-180,-270,0,90,180,-90]),
      str(np.degrees(JOINT_OFFSETS)))

print("[2] map_joints matches the original algorithm exactly")
t = GelloTeleop(target='sim')
def orig_map(prev, g):
    raw = np.zeros(6)
    for i in range(6):
        raw[i] = g[i]*JOINT_SCALES[i] + JOINT_OFFSETS[i]
    if prev is not None:
        un = np.zeros(6)
        for i in range(6):
            d = raw[i]-prev[i]
            un[i] = prev[i] + np.arctan2(np.sin(d), np.cos(d))
        return SMOOTH_ALPHA*prev + (1-SMOOTH_ALPHA)*un
    return raw.copy()
rng = np.random.default_rng(0)
prev = None; worst = 0.0
for _ in range(500):
    g = rng.uniform(-np.pi, np.pi, 7)
    exp = orig_map(prev, g)
    got = t.map_joints(g)
    worst = max(worst, float(np.max(np.abs(exp-got))))
    prev = exp.copy()
check("identical over 500 random inputs", worst < 1e-12, f"max diff {worst:.2e}")

print("[3] gripper mapping matches the original formula")
worst = 0.0
for j6 in np.linspace(-np.pi, np.pi, 200):
    g = np.zeros(7); g[6] = j6
    d = np.degrees(j6)
    exp = float(np.clip((GRIPPER_J6_OPEN_DEG-d)/(GRIPPER_J6_OPEN_DEG-GRIPPER_J6_CLOSED_DEG)*255.0, 0, 255))
    worst = max(worst, abs(exp - t.gripper_ctrl_from_j6(g)))
check("identical over the full J6 range", worst < 1e-12, f"max diff {worst:.2e}")
check("no J6 reading -> None (falls back to the G key)",
      t.gripper_ctrl_from_j6(np.zeros(6)) is None and t.gripper_ctrl_from_j6(None) is None)

print("[4] sim backend gets no safety filtering (unchanged behaviour)")
check("sim backend has no filter", not hasattr(t.backend, 'filter'))
check("sim backend is_real False", t.backend.is_real is False)
check("sim auto-engage still enabled", t.engage_params()[2] is True)
check("sim engage reference is UR5E_HOME", np.allclose(t.engage_reference(), UR5E_HOME))

print(f"\n{fails} failures")
sys.exit(1 if fails else 0)
