"""Engagement-rule tests for the real-hardware teleop loop.

Runs GelloTeleop._loop against a stub backend, so the state machine is
checked without MuJoCo, without RTDE, and without a GELLO arm.

    python teleop/real/test_engagement.py

The properties here are the ones that decide whether a physical arm starts
moving when it should not:

    [1] real mode never auto-engages, however well aligned GELLO is
    [2] a manual engage request is refused while GELLO is misaligned
    [3] an aligned manual engage ramps from the robot's measured pose
    [4] a backend step failure auto-disengages and stops sending
    [5] a missing GELLO reading holds rather than engaging
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from teleop.gello_teleop import (GelloTeleop, UR5E_HOME, JOINT_OFFSETS,
                                 JOINT_SCALES)
from teleop.real.backends import TeleopBackend

MEASURED = UR5E_HOME + np.radians([3.0, -2.0, 1.0, 0.0, 0.0, 0.0])

class StubReal(TeleopBackend):
    name, is_real = "stub-real", True
    def __init__(self):
        self.sent = []; self.held = 0; self.engaged = 0; self.disengaged = 0
        self.fail_after = None; self.frames = 0; self.limit = 60
    def connect(self): return True
    def get_current_joints(self): return MEASURED.copy()
    def engage(self, q): self.engaged += 1
    def disengage(self): self.disengaged += 1
    def step(self, target, g):
        self.sent.append(None if target is None else np.asarray(target).copy())
        if self.fail_after is not None and len(self.sent) >= self.fail_after:
            return False, "stub protective stop"
        return True, "ok"
    def hold(self, q, g): self.held += 1
    def is_running(self):
        self.frames += 1; return self.frames < self.limit
    def status_line(self): return "stub"
    def close(self): pass

def make(gello_deg_offset):
    t = GelloTeleop.__new__(GelloTeleop)   # skip MuJoCo entirely
    from teleop.real import config as rc
    t.real_config = rc
    t.backend = StubReal()
    t.prev_angles = None; t.gripper_closed = False; t.viewer = None
    t.headless = True; t.target = "real"
    t.gello_connected = True
    t.data = None; t.model = None; t.joint_qpos_ids = None
    target_mapped = MEASURED + np.radians(gello_deg_offset)
    inv = [(target_mapped[i] - JOINT_OFFSETS[i]) / JOINT_SCALES[i] for i in range(6)]
    ang = np.array(inv + [np.radians(27.9)])
    class G:
        def read_joint_angles(self): return ang
        def disconnect(self): pass
    t.gello = G()
    # bypass the sim reset in run(): call _loop directly
    return t

def flags(**kw):
    f = {"engage": False, "disengage": False, "gripper": False, "camera": False, "quit": False}
    f.update(kw); return f

fails = 0
def check(label, cond):
    global fails
    print(("  [ok]   " if cond else "  [FAIL] ") + label)
    if not cond: fails += 1

print("[1] real mode never auto-engages, even perfectly aligned")
t = make([0]*6); thr, ramp, auto = t.engage_params()
check("auto disabled", auto is False)
t._loop(flags(), thr, ramp, auto)
check("nothing sent", len(t.backend.sent) == 0)
check("engage never called", t.backend.engaged == 0)
check("hold called every frame", t.backend.held > 50)

print("[2] manual engage refused when misaligned (20deg > 10deg limit)")
t = make([20,0,0,0,0,0]); thr, ramp, auto = t.engage_params()
t.backend.limit = 10
t._loop(flags(engage=True), thr, ramp, auto)
check("nothing sent", len(t.backend.sent) == 0)
check("engage never called", t.backend.engaged == 0)

print("[3] manual engage accepted when aligned (3deg < 10deg)")
t = make([3,0,0,0,0,0]); thr, ramp, auto = t.engage_params()
t._loop(flags(engage=True), thr, ramp, auto)
check("engage called once", t.backend.engaged == 1)
check("targets streamed", len(t.backend.sent) > 40)
first = t.backend.sent[0]
check("first target == measured pose (ramp starts from the robot)",
      np.allclose(first, MEASURED, atol=1e-6))
check("ramp is monotonic toward the goal",
      abs(t.backend.sent[-1][0] - (MEASURED[0]+np.radians(3))) <
      abs(first[0] - (MEASURED[0]+np.radians(3))))

print("[4] backend step failure auto-disengages")
t = make([3,0,0,0,0,0]); thr, ramp, auto = t.engage_params()
t.backend.fail_after = 5
t._loop(flags(engage=True), thr, ramp, auto)
check("stopped sending after the failure", len(t.backend.sent) == 5)
check("disengage called", t.backend.disengaged >= 1)
check("returned to holding", t.backend.held > 0)

print("[5] no GELLO reading -> hold, never engage")
t = make([0]*6); thr, ramp, auto = t.engage_params()
t.gello.read_joint_angles = lambda: None
t._loop(flags(engage=True), thr, ramp, auto)
check("nothing sent", len(t.backend.sent) == 0)
check("engage never called", t.backend.engaged == 0)

print(f"\n{fails} failures")
sys.exit(1 if fails else 0)
