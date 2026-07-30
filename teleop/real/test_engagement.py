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
                                 JOINT_SCALES, main, parse_args)
from teleop.real.backends import TeleopBackend

MEASURED = UR5E_HOME + np.radians([3.0, -2.0, 1.0, 0.0, 0.0, 0.0])

class StubReal(TeleopBackend):
    name, is_real = "stub-real", True
    def __init__(self):
        self.sent = []; self.held = 0; self.engaged = 0; self.disengaged = 0
        self.events = []
        self.fail_after = None; self.frames = 0; self.limit = 60
    def connect(self): return True
    def get_current_joints(self): return MEASURED.copy()
    def engage(self, q):
        self.engaged += 1
        self.events.append("backend_engage")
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
    t.recorder = None; t.camera_stream = None; t.external_camera_stream = None
    t.camera_preview = None; t.state_sampler = None
    t._recording_prepared = False; t._recording_output_root = None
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

print("[0] recording task names are required and path-safe")
args = parse_args(["--target", "mirror", "--record-dir", "data",
                   "--task", "pick_banana"])
check("valid task is accepted", args.task == "pick_banana")
try:
    parse_args(["--record-dir", "data", "--task", "Pick Banana"])
except SystemExit as exc:
    invalid_task_rejected = exc.code == 2
else:
    invalid_task_rejected = False
check("uppercase and spaces are rejected", invalid_task_rejected)
check("recording without a task exits before hardware setup",
      main(["--target", "real", "--record-dir", "data"]) == 2)

print("[1] real mode never auto-engages, even perfectly aligned")
t = make([0]*6); thr, ramp, auto = t.engage_params()
check("auto disabled", auto is False)
t._loop(flags(), thr, ramp, auto)
check("nothing sent", len(t.backend.sent) == 0)
check("engage never called", t.backend.engaged == 0)
check("hold called every frame", t.backend.held > 50)

print("[1b] preparing recording opens cameras but creates no session")
t = make([0]*6)
camera_start_calls = []
t._start_camera_streams = lambda external, preview=False: camera_start_calls.append(
    (external, preview))
t.prepare_recording("/tmp/unused-session-root", task="pick_banana",
                    external_camera="/dev/video0", preview=True)
check("camera streams started for preview", camera_start_calls == [("/dev/video0", True)])
check("no recorder before successful engagement", t.recorder is None)
check("recording marked prepared", t._recording_prepared is True)
check("prepared root is scoped to the task",
      t._recording_output_root == "/tmp/unused-session-root/pick_banana")
check("task is retained for session metadata", t._recording_task == "pick_banana")

print("[2] manual engage refused when misaligned (20deg > 10deg limit)")
t = make([20,0,0,0,0,0]); thr, ramp, auto = t.engage_params()
t.backend.limit = 10
t._recording_prepared = True
record_start_calls = []
t.start_recording = lambda: record_start_calls.append(True)
t._loop(flags(engage=True), thr, ramp, auto)
check("nothing sent", len(t.backend.sent) == 0)
check("engage never called", t.backend.engaged == 0)
check("refused alignment creates no session", record_start_calls == [])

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

print("[3b] recording session starts before an aligned manual engagement")
t = make([3,0,0,0,0,0]); thr, ramp, auto = t.engage_params()
t._recording_prepared = True
def begin_session():
    t.backend.events.append("recording_started")
    t._recording_prepared = False
t.start_recording = begin_session
t._loop(flags(engage=True), thr, ramp, auto)
check("recording starts before backend arm motion",
      t.backend.events[:2] == ["recording_started", "backend_engage"])

print("[3c] recording setup failure refuses an aligned engagement")
t = make([3,0,0,0,0,0]); thr, ramp, auto = t.engage_params()
t._recording_prepared = True
def fail_session():
    raise RuntimeError("simulated recorder failure")
t.start_recording = fail_session
t._loop(flags(engage=True), thr, ramp, auto)
check("backend is never engaged after recorder failure", t.backend.engaged == 0)
check("no target is streamed after recorder failure", len(t.backend.sent) == 0)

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
t._recording_prepared = True
record_start_calls = []
t.start_recording = lambda: record_start_calls.append(True)
t._loop(flags(engage=True), thr, ramp, auto)
check("nothing sent", len(t.backend.sent) == 0)
check("engage never called", t.backend.engaged == 0)
check("missing GELLO creates no session", record_start_calls == [])

print(f"\n{fails} failures")
sys.exit(1 if fails else 0)
