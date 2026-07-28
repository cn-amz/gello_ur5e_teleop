"""Real-hardware configuration — single source of truth for physical robot constants.

Mirrors the role docs/TECHNICAL_REFERENCE.md plays for the simulation: if a
number describing the real UR5e or the real gripper needs to change, it
changes here and nowhere else.

Every value here can be overridden from the command line or the environment
so nothing has to be edited to try a different robot.
"""

import os

import numpy as np

# ── UR5e network ───────────────────────────────────────────────────
# 硬件清单.md records 192.168.1.10 (static). Note the ur_ws ROS history
# used 192.168.1.105 for a UR5e, so verify against the teach pendant
# (Settings → System → Network) before trusting either.
UR5E_IP = os.environ.get("UR5E_IP", "192.168.1.10")

PORT_DASHBOARD = 29999   # robotmode / safetymode / remote-control queries
PORT_RTDE      = 30004   # RTDE — the interface we actually control through

CONNECT_TIMEOUT = 2.0    # seconds, TCP reachability probe

# ── Control loop ───────────────────────────────────────────────────
# UR5e RTDE runs at 500 Hz internally; 100 Hz servoJ is the usual teleop
# rate and leaves headroom for the GELLO read. check_hardware.py measures
# the actual GELLO read period — if it cannot sustain this, drop the rate.
#
# Measured 2026-07-27 on this machine: the GELLO GroupSyncRead takes 19.0ms
# (median 19.0, min 18.8, max 19.2 over 300 reads — a hard floor, not jitter),
# so 52.6 Hz is the ceiling. The cost is the FT232R's 16ms latency_timer, not
# the 1 Mbps bus. The control loop must not outrun its own input: at 100 Hz
# half the frames would re-send a stale reading, which makes the rate limiter
# see zero motion and then a double-size step.
#
# To get back to 100 Hz, drop the adapter's latency timer to 1ms (needs root):
#   echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB1/latency_timer
# or persistently, in the same udev rule that creates /dev/gello:
#   ATTR{device/latency_timer}="1"
# then re-run check_hardware and raise this back to 100.0.
CONTROL_FREQUENCY = 50.0
CONTROL_DT = 1.0 / CONTROL_FREQUENCY

# servoJ tuning. speed/acceleration are ignored by the current ur_rtde
# implementation; time/lookahead/gain are the parameters that matter.
SERVOJ_LOOKAHEAD_TIME = 0.1    # s, range [0.03, 0.2] — trajectory smoothing
SERVOJ_GAIN = 300.0            # range [100, 2000] — position tracking gain

# Watchdog: if we stop sending inputs at this rate the controller shuts
# the control script down instead of holding a stale target.
WATCHDOG_MIN_FREQUENCY = 10.0

# moveJ is used for the controlled return to home — never servoJ, which
# has no path planning and would take a straight line at full gain.
MOVEJ_SPEED = 0.4              # rad/s
MOVEJ_ACCELERATION = 0.8       # rad/s^2

# ── Safety limits (conservative preset) ────────────────────────────
# These are the hard filter applied to every target before it reaches
# servoJ. See safety.py for the order they are enforced in.

MAX_JOINT_VELOCITY = 0.5       # rad/s  (~30 deg/s) per joint
MAX_JOINT_ACCELERATION = 2.0   # rad/s^2 per joint

# Software joint limits, held inside the real UR5e range by ~10 deg so a
# filter rounding error can never reach a hardware limit stop.
JOINT_LIMIT_MARGIN = np.radians(10.0)
JOINT_LIMITS_LOWER = np.full(6, -np.pi + JOINT_LIMIT_MARGIN)
JOINT_LIMITS_UPPER = np.full(6,  np.pi - JOINT_LIMIT_MARGIN)

# Single-frame jump rejection. GELLO is backdriven and unpowered; a
# dropped Dynamixel packet or a hand slipping off shows up as a step
# change far larger than any human motion at 100 Hz.
MAX_FRAME_JUMP = np.radians(15.0)

# Largest believable *input* speed, used to scale MAX_FRAME_JUMP when frames
# are dropped. A fast human joint peaks around 300-500°/s, so 750°/s is safely
# above anything an operator can do and far below the apparent speed of a
# corrupt Dynamixel packet, which is what stage 2 exists to catch.
#
# Deliberately an absolute constant, NOT MAX_FRAME_JUMP / CONTROL_DT. It
# describes how fast a human arm can move, which has nothing to do with our
# loop rate; deriving it from CONTROL_DT meant that halving the control rate
# silently halved the corrupt-packet threshold.
MAX_INPUT_VELOCITY = np.radians(750.0)

# How far the leader may get ahead of the robot before the correspondence is
# considered lost. The rate limiter makes the robot lag whenever the operator
# outpaces MAX_JOINT_VELOCITY; a small lag is normal and catches up. A large
# one is a hazard: the arm looks stationary, the operator keeps going, and
# then it sweeps the whole accumulated distance. Past this the filter
# disengages instead.
MAX_TRACKING_LAG = np.radians(30.0)

# How long we tolerate consecutive invalid/rejected reads before giving
# up on the teleop session and disengaging.
STALE_INPUT_TIMEOUT = 0.2      # seconds

# Table-height floor, expressed in the UR5e *base* frame. The real base
# is bolted to the table surface, so base-frame z < 0 is below the table.
# 3 cm of clearance keeps the tool from grazing the surface.
MIN_TCP_HEIGHT = 0.03          # m, base frame

# ── Engagement (real hardware is stricter than sim) ────────────────
# Auto-engage is deliberately disabled on hardware: a collapsed GELLO can
# transiently read close to the robot pose while the operator is not
# holding it. SPACE is required.
REAL_ENGAGE_THRESHOLD = np.radians(10.0)
REAL_ENGAGE_RAMP_TIME = 2.0
REAL_ENGAGE_AUTO = False

# ── DH (Dahuan) AG-100 gripper ─────────────────────────────────────
# Serial: Modbus-RTU over the FTDI adapter aliased by udev.
GRIPPER_PORT = os.environ.get("DH_GRIPPER_PORT", "/dev/dh_gripper")
GRIPPER_BAUDRATE = 115200
GRIPPER_SLAVE_ID = 1
GRIPPER_TIMEOUT = 0.1          # s, Modbus round trip is ~5 ms

# Write rate. A Modbus round trip inside the 100 Hz joint loop would
# halve the control rate, so the gripper runs on its own thread.
GRIPPER_UPDATE_RATE = 10.0     # Hz

# Holding registers (function code 0x06 write / 0x03 read).
#
# CAUTION: taken from the DH Robotics common register map shared by the
# AG-95 / AG-100 / PGC series. ur_ws contains only build artifacts, no
# driver source, so this could not be cross-checked locally. Verify with
#     python -m teleop.real.dh_gripper --selftest
# before trusting the gripper in a teleop session.
REG_INITIALIZE      = 0x0100   # write 1 → run the calibration sweep
REG_FORCE           = 0x0101   # 20-100 (%)
REG_POSITION        = 0x0103   # 0-1000 (0 = closed, 1000 = open)
REG_SPEED           = 0x0104   # 1-100 (%)
REG_INIT_STATUS     = 0x0200   # 0 = not initialized, 1 = done, 2 = running
REG_GRIP_STATUS     = 0x0201   # 0 moving, 1 at target, 2 gripping, 3 dropped
REG_POSITION_FB     = 0x0202   # 0-1000 measured position

GRIPPER_POS_MIN = 0            # fully closed
GRIPPER_POS_MAX = 1000         # fully open
GRIPPER_DEFAULT_FORCE = 30     # %, gentle — raise once grasping is verified
GRIPPER_DEFAULT_SPEED = 50     # %

# ── Simulation ↔ real joint convention ─────────────────────────────
# MuJoCo menagerie UR5e joint signs/zeros are believed to match the real
# controller's getActualQ() 1:1, but this has NOT been verified against
# hardware. check_hardware.py compares MuJoCo forward kinematics against
# RTDE getActualTCPPose() to confirm. If a mismatch shows up, correct it
# here — never by touching JOINT_OFFSETS, which is paired with UR5E_HOME.
SIM_TO_REAL_SIGN = np.ones(6)
SIM_TO_REAL_OFFSET = np.zeros(6)

# ── Robot mode / safety mode enums (ur_rtde getRobotMode) ──────────
ROBOT_MODE_NAMES = {
    -1: "NO_CONTROLLER", 0: "DISCONNECTED", 1: "CONFIRM_SAFETY",
    2: "BOOTING", 3: "POWER_OFF", 4: "POWER_ON", 5: "IDLE",
    6: "BACKDRIVE", 7: "RUNNING", 8: "UPDATING_FIRMWARE",
}
ROBOT_MODE_RUNNING = 7

SAFETY_MODE_NAMES = {
    1: "NORMAL", 2: "REDUCED", 3: "PROTECTIVE_STOP", 4: "RECOVERY",
    5: "SAFEGUARD_STOP", 6: "SYSTEM_EMERGENCY_STOP",
    7: "ROBOT_EMERGENCY_STOP", 8: "VIOLATION", 9: "FAULT",
}
SAFETY_MODE_NORMAL = 1
