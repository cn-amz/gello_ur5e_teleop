"""RealBackend integration tests — no hardware, no MuJoCo required.

Exercises the full step() path with a fake robot standing in for RTDE, so
every safety property is checked against the code the real session runs
rather than against SafetyFilter in isolation.

    python teleop/real/test_backends.py

Each group asserts a property that matters on hardware:

    [1]  engaging misaligned refuses rather than lurching
    [2]  a corrupt packet holds the pose, keeps the stream alive
    [3]  feasible motion is tracked within the velocity/accel caps
    [4]  outpacing the caps disengages without ever taking a large step
    [5]  a floor veto holds position while keeping servoJ streaming
    [6]  a floor veto that engages mid-motion stops the descent
    [7]  a protective stop ends the command stream
    [8]  hold() sends no motion, but does keep the watchdog alive
    [8b] every engaged frame leaves some RTDE input for the watchdog
    [9]  a sustained GELLO dropout requests disengage
    [10] disengage() stops the robot
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from teleop.real.backends import (
    BackendStepResult, MirrorBackend, RealBackend, SimBackend,
)
from teleop.real import config as rc
from teleop.real.ur5e_rtde import UR5eRTDE

START = np.array([-1.57, -1.57, -1.57, -1.57, 1.57, 0.0])

class FakeRobot:
    def __init__(self):
        self.sent = []; self.stops = 0; self.healthy = True
        self.kicks = 0; self.armed = False; self.servo_ok = True
    def get_joint_positions(self): return START.copy()
    def servo_joints(self, q):
        self.sent.append(np.asarray(q).copy())
        return self.servo_ok
    def keep_alive(self):
        # Kicks before arming are silently dropped by the real driver, and a
        # fake that counted them would hide the ordering bug this models.
        if self.armed: self.kicks += 1
        return True
    def arm_watchdog(self): self.armed = True; return True
    def servo_stop(self): self.stops += 1
    def is_healthy(self): return (self.healthy, "ok" if self.healthy else "protective stop")
    def disconnect(self): pass

fails = 0
def check(label, cond, detail=""):
    global fails
    print(("  [ok]   " if cond else "  [FAIL] ") + label + (f" — {detail}" if detail else ""))
    if not cond: fails += 1

def new(fk=lambda q: 0.35):
    b = RealBackend(dry_run=True, use_gripper=False, fk_check=fk)
    b.robot = FakeRobot(); b.start_loop(); b.engage(START)
    return b

print("[0] simulated gripper writes immediately confirm their control")
class FakeSim:
    def __init__(self):
        self.data = type("Data", (), {"ctrl": np.zeros(7)})()
        self.actuator_ids = list(range(6))
        self.gripper_actuator_id = 6
    def physics_step(self): pass

sim = SimBackend(FakeSim())
simulated_gripper = sim.step(START, 127.5)
check("simulated gripper write is reported applied",
      simulated_gripper.gripper_applied is True)
check("simulated gripper write reports its control",
      simulated_gripper.gripper_applied_ctrl == 127.5)

for input_name, gripper_input in (
        ("NaN", np.nan),
        ("infinity", np.inf),
        ("vector", np.array([255.0])),
        ("ragged", [[255.0], [255.0, 0.0]])):
    step_sim = FakeSim()
    try:
        step_result = SimBackend(step_sim).step(START, gripper_input)
        step_safe = (step_result.gripper_applied is False and
                     step_result.gripper_applied_ctrl is None and
                     step_result.gripper_permission == "blocked" and
                     step_sim.data.ctrl[6] == 0.0)
    except Exception:
        step_safe = False
    check(f"sim step blocks {input_name} gripper input", step_safe)

    hold_sim = FakeSim()
    try:
        hold_result = SimBackend(hold_sim).hold(START, gripper_input)
        hold_safe = hold_result is True and hold_sim.data.ctrl[6] == 0.0
    except Exception:
        hold_safe = False
    check(f"sim hold blocks {input_name} gripper input", hold_safe)

print("[1] engaging with a large mismatch refuses to move the arm")
b = new()
ok, msg = b.step(START + 1.0, 0.0)     # 57.3 deg off
check("step reported not-ok", ok is False, msg)
check("nothing sent to the robot", len(b.robot.sent) == 0)

print("[2] a corrupt packet mid-session is rejected, the arm holds")
b = new()
for _ in range(10): b.step(START, 0.0)
held = b.robot.sent[-1].copy()
ok, msg = b.step(START + np.radians([20,0,0,0,0,0]), 0.0)   # >15 deg spike
check("still ok (hold, not disengage)", ok is True, msg)
check("re-sent the held pose", np.allclose(b.robot.sent[-1], held, atol=1e-12))
check("counted as a jump rejection", b.filter.stats["jump_rejected"] == 1)

print("[3] motion inside the cap is tracked and rate-limited")
b = new()
cmd = START.copy(); prev = None; prev_v = None
worst_v = worst_a = 0.0
disengaged = False
for _ in range(400):
    cmd = cmd + np.radians([25.0,0,0,0,0,0]) * rc.CONTROL_DT
    ok, msg = b.step(cmd, 0.0)
    if not ok: disengaged = True; break
    cur = b.robot.sent[-1]
    if prev is not None:
        v = (cur - prev) / rc.CONTROL_DT
        worst_v = max(worst_v, float(np.max(np.abs(v))))
        if prev_v is not None:
            worst_a = max(worst_a, float(np.max(np.abs(v - prev_v))) / rc.CONTROL_DT)
        prev_v = v
    prev = cur
check("never disengaged", not disengaged)
check(f"peak velocity {np.degrees(worst_v):.2f} <= cap {np.degrees(rc.MAX_JOINT_VELOCITY):.0f} deg/s",
      worst_v <= rc.MAX_JOINT_VELOCITY * 1.05)
check(f"peak acceleration {np.degrees(worst_a):.1f} <= cap {np.degrees(rc.MAX_JOINT_ACCELERATION):.0f} deg/s^2",
      worst_a <= rc.MAX_JOINT_ACCELERATION * 1.05)
check("the arm travelled", np.degrees(b.robot.sent[-1][0] - START[0]) > 90,
      f"{np.degrees(b.robot.sent[-1][0]-START[0]):.1f} deg")

print("[3b] backend result exposes the filtered target without bypassing safety")
b = new()
result = b.step(START + np.radians([25, 0, 0, 0, 0, 0]) * rc.CONTROL_DT, 0.0)
check("result carries the streamed safety target",
      result.filtered_joint_target is not None and
      np.allclose(result.filtered_joint_target, b.robot.sent[-1]))
check("result carries safety clamp stages",
      isinstance(result.filter_clamped, tuple))
check("last safe target is a finite independent copy",
      np.all(np.isfinite(b.last_safe_joint_target)) and
      b.last_safe_joint_target is not b.filter.prev_target)
check("missing fake velocity telemetry remains optional",
      b.get_current_joint_velocities() is None)
b.robot.get_joint_velocities = lambda: np.arange(6, dtype=np.float64)
check("backend delegates available velocity telemetry",
      np.array_equal(b.get_current_joint_velocities(), np.arange(6)))

print("[3c] RTDE velocity telemetry uses the simulation joint convention")
driver = UR5eRTDE(dry_run=True)
driver.receive = type(
    "FakeReceive", (), {"getActualQd": lambda self: np.arange(1, 7)}
)()
original_sign = rc.SIM_TO_REAL_SIGN
rc.SIM_TO_REAL_SIGN = np.array([-1, 1, -1, 1, -1, 1], dtype=np.float64)
try:
    converted_velocity = driver.get_joint_velocities()
finally:
    rc.SIM_TO_REAL_SIGN = original_sign
check("RTDE velocities apply SIM_TO_REAL_SIGN",
      np.array_equal(converted_velocity, [-1, 2, -3, 4, -5, 6]))

print("[4] outpacing the cap eventually disengages, never lurches")
b = new()
cmd = START.copy(); msg = None
for _ in range(2000):
    cmd = cmd + np.radians([60.0,0,0,0,0,0]) * rc.CONTROL_DT
    ok, msg = b.step(cmd, 0.0)
    if not ok: break
check("disengaged", ok is False, msg)
steps = np.abs(np.diff(np.array(b.robot.sent)[:,0]))
check(f"largest single step {np.degrees(steps.max()):.4f} deg stayed within the cap",
      steps.max() <= rc.MAX_JOINT_VELOCITY * rc.CONTROL_DT * 1.05)

print("[5] TCP floor veto: the stream continues but the pose never advances")
b = new(fk=lambda q: 0.01)
floor_result = None
for _ in range(30):
    floor_result = b.step(START + np.radians([2,0,0,0,0,0]), 0.0)
check("servoJ stream kept alive", len(b.robot.sent) == 30)
moved = max(float(np.max(np.abs(s - START))) for s in b.robot.sent)
check("every sent target equals the held pose", moved < 1e-12,
      f"max deviation {np.degrees(moved):.9f} deg")
check("counted as floor vetoes", b.filter.stats["floor_vetoed"] == 30)
check("floor veto reports the previously held target and reason",
      np.allclose(floor_result.filtered_joint_target, START) and
      "below floor" in floor_result.filter_reason)

print("[6] a floor veto engaged mid-motion stops descent")
heights = {"z": 0.35}
b = new(fk=lambda q: heights["z"])
for _ in range(50): b.step(START + np.radians([5,0,0,0,0,0]), 0.0)
mid = b.robot.sent[-1].copy()
heights["z"] = 0.01
for _ in range(50): b.step(START + np.radians([5,0,0,0,0,0]), 0.0)
check("no further motion once vetoed",
      np.allclose(b.robot.sent[-1], mid, atol=1e-12),
      f"{np.degrees(np.max(np.abs(b.robot.sent[-1]-mid))):.9f} deg")

print("[7] unhealthy robot ends the stream")
b = new(); b.robot.healthy = False; b._last_health_check = time.time() - 2.0
ok, msg = b.step(START + 0.01, 0.0)
check("step returned not-ok", ok is False, msg)

print("[7b] the watchdog is armed by start_loop(), not by connect()")
# Measured 2026-07-27: arming in connect() left ~387ms of GELLO setup
# (scan_bus 282ms + torque_disable 101ms) before the first kick, four times
# the 100ms tolerance. The script was already dead when the operator engaged,
# so kicks counted up (1477) while isProgramRunning stayed False.
b = RealBackend(dry_run=True, use_gripper=False, fk_check=lambda q: 0.35)
b.robot = FakeRobot()
check("not armed straight after connect", b.robot.armed is False)
b.hold(START, 0.0)
check("a pre-loop hold kicks nothing", b.robot.kicks == 0)
b.start_loop()
check("armed by start_loop", b.robot.armed is True)
b.hold(START, 0.0)
check("kicks once armed", b.robot.kicks == 1)

print("[8] hold() sends no motion, but keeps the watchdog alive")
b = new()
for _ in range(50): b.hold(START + 1.0, 0.0)
check("no servoJ during hold", len(b.robot.sent) == 0)
# Measured 2026-07-27: hold() sending literally nothing starved the RTDE
# watchdog, the control script shut down, and all 1187 subsequent servoJ
# commands were refused. The kick carries no target, so it cannot move the
# arm — both halves of this property have to hold at once.
check("watchdog kicked every hold frame", b.robot.kicks == 50,
      f"{b.robot.kicks} kicks in 50 frames")

print("[8c] watchdog-only hold never changes the gripper")
class FakeGripper:
    def __init__(self):
        self.commands = []
        self.acknowledged_ctrl = None
    def set_from_ctrl_255(self, ctrl):
        if not self.commands or self.commands[-1] != ctrl:
            self.commands.append(ctrl)
        return self.acknowledged_ctrl == ctrl
b = new(); b.gripper = FakeGripper()
try:
    b.hold(START, None)
    hold_without_gripper_raised = False
except Exception:
    hold_without_gripper_raised = True
check("watchdog-only hold accepts None", not hold_without_gripper_raised)
check("watchdog-only hold does not write gripper", b.gripper.commands == [])

print("[8d] a rejected servoJ stops the autonomy command stream")
b = new(); b.robot.servo_ok = False; b.gripper = FakeGripper()
ok, msg = b.step(START, 255.0)
check("step reports the servoJ rejection", ok is False, msg)
check("rejected servoJ does not update gripper", b.gripper.commands == [])

print("[8e] a floor-vetoed action may close but never open the gripper")
b = new(fk=lambda q: 0.01); b.gripper = FakeGripper()
queued_close = b.step(START, 255.0)
ok, msg = queued_close
check("floor veto remains a hold", ok is True, msg)
check("floor veto grants close-only permission",
      queued_close.gripper_permission == "close_only")
check("floor veto applies a closing command", b.gripper.commands == [255.0])
check("queued close is not reported applied",
      queued_close.gripper_applied is False)

b.gripper.acknowledged_ctrl = 255.0
acknowledged_close = b.step(START, 255.0)
check("acknowledged close is reported applied once",
      acknowledged_close.gripper_applied is True)
check("acknowledged close is not reported applied twice",
      b.step(START, 255.0).gripper_applied is False)

open_attempt = b.step(START, 0.0)
check("floor veto remains close-only on a later action",
      open_attempt.gripper_permission == "close_only")
check("floor veto never opens a gripper", b.gripper.commands == [255.0])
check("blocked opening is not reported applied", open_attempt.gripper_applied is False)

failed_writer = new(fk=lambda q: 0.01); failed_writer.gripper = FakeGripper()
for _ in range(3):
    failed_write = failed_writer.step(START, 255.0)
check("failed Modbus writes are never reported applied",
      failed_write.gripper_applied is False)

print("[8e1] acknowledged deadband commands name their effective control")
b = new(); b.gripper = FakeGripper()
check("unacknowledged gripper command is not applied",
      b.step(START, 255.0).gripper_applied is False)
b.gripper.acknowledged_ctrl = 255.0
deadband_ack = b.step(START, 254.5)
check("deadband acknowledgement is reported", deadband_ack.gripper_applied)
check("deadband acknowledgement names effective control",
      deadband_ack.gripper_applied_ctrl == 255.0)

for ctrl_name, ctrl in (("NaN", np.nan), ("infinity", np.inf)):
    for path_name, fk in (("normal", lambda q: 0.35),
                          ("floor veto", lambda q: 0.01)):
        b = new(fk=fk); b.gripper = FakeGripper()
        invalid = b.step(START, ctrl)
        check(f"{path_name} blocks {ctrl_name} gripper input",
              invalid.gripper_permission == "blocked")
        check(f"{path_name} does not apply {ctrl_name} gripper input",
              invalid.gripper_applied is False and b.gripper.commands == [])

b = new(); b.gripper = FakeGripper()
non_scalar = b.step(START, np.array([255.0]))
check("non-scalar gripper input is blocked",
      non_scalar.gripper_permission == "blocked"
      and non_scalar.gripper_applied is False
      and b.gripper.commands == [])

for path_name, fk in (("normal", lambda q: 0.35),
                      ("floor veto", lambda q: 0.01)):
    b = new(fk=fk); b.gripper = FakeGripper()
    blocked = b.step(START, [[255.0], [255.0, 0.0]])
    check(f"{path_name} blocks ragged gripper input",
          blocked.gripper_permission == "blocked" and
          blocked.gripper_applied is False and b.gripper.commands == [])

b = new(); b.gripper = FakeGripper()
invalid_arm = b.step(np.full(6, np.nan), 255.0)
check("invalid arm input keeps gripper blocked",
      invalid_arm.gripper_permission == "blocked")
check("invalid arm input does not close gripper", b.gripper.commands == [])

print("[8f] mirror retains the real backend's gripper permission")
class FakeMirrorReal:
    def __init__(self):
        self.filter = type("Filter", (), {"prev_target": START.copy()})()
    def step(self, joint_target, gripper_ctrl):
        return BackendStepResult(True, "floor hold", True, "close_only", 255.0)

class FakeMirrorSim:
    def __init__(self): self.steps = []
    def step(self, joint_target, gripper_ctrl):
        self.steps.append((joint_target.copy(), gripper_ctrl))

mirror = MirrorBackend.__new__(MirrorBackend)
mirror.real = FakeMirrorReal(); mirror.sim = FakeMirrorSim()
mirrored = mirror.step(START, 255.0)
check("mirror preserves close-only permission",
      mirrored.gripper_permission == "close_only",
      mirrored.gripper_permission)
check("mirror shows the applied close command",
      len(mirror.sim.steps) == 1 and
      np.array_equal(mirror.sim.steps[0][0], START) and
      mirror.sim.steps[0][1] == 255.0)

print("[8b] every engaged frame feeds the watchdog somehow")
# The watchdog does not care whether the input is a servoJ or a kick, only
# that one arrives. So the invariant is per-frame coverage: no engaged frame
# may leave the controller with no RTDE input at all. A floor veto satisfies
# it by re-sending the held target (see [5]); a hold satisfies it by kicking.
for label, fk in (("normal", lambda q: 0.35), ("floor-vetoed", lambda q: 0.02)):
    b = new(fk=fk)
    frames = 20
    for _ in range(frames): b.step(START, 0.0)
    covered = len(b.robot.sent) + b.robot.kicks
    check(f"{label}: every frame produced RTDE input", covered >= frames,
          f"{len(b.robot.sent)} servoJ + {b.robot.kicks} kicks over {frames} frames")

print("[9] a sustained GELLO dropout requests disengage")
b = new()
b.step(START, 0.0)
t0 = time.time(); res = None
for _ in range(60):
    ok, msg = b.step(None, 0.0)
    if not ok: res = msg; break
    time.sleep(0.01)
check("disengage requested", res is not None, res or "never")
check("within the staleness window",
      time.time() - t0 < rc.STALE_INPUT_TIMEOUT + 0.15,
      f"{time.time()-t0:.2f}s (timeout {rc.STALE_INPUT_TIMEOUT}s)")

print("[10] disengage stops the robot")
b = new(); b.disengage()
check("servo_stop called", b.robot.stops == 1)

print(f"\n{fails} failures")
sys.exit(1 if fails else 0)
