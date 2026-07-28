"""
GELLO arm driver using Dynamixel SDK.

Reads joint positions from backdriven Dynamixel motors over U2D2/USB.
Motor IDs 1-6 = UR5e joints, ID 7 = gripper signal.
"""

import os

from dynamixel_sdk import (
    PortHandler, PacketHandler, GroupSyncRead, GroupSyncWrite,
    COMM_SUCCESS, DXL_LOBYTE, DXL_HIBYTE, DXL_LOWORD, DXL_HIWORD,
)
import numpy as np


def _resolve_device_port():
    """Prefer the stable udev alias; fall back to the raw ttyUSB node.

    Both the GELLO adapter and the DH gripper are FTDI FT232R, so ttyUSB
    numbering swaps depending on plug order. /dev/gello is pinned to the
    GELLO adapter's serial number in
    /etc/udev/rules.d/99-robot-serial.rules — with two FTDI devices on the
    bus, the alias is the only safe way to address it.
    """
    override = os.environ.get("GELLO_PORT")
    if override:
        return override
    for candidate in ("/dev/gello", "/dev/ttyUSB0"):
        if os.path.exists(candidate):
            return candidate
    return "/dev/gello"


# ── Configuration ──────────────────────────────────────────────────
# Update these to match your GELLO setup (check Dynamixel Wizard)
DEVICE_PORT = _resolve_device_port()   # udev alias, or GELLO_PORT env override
BAUDRATE    = 1000000            # 1 Mbps (需先在 Dynamixel Wizard 中修改电机波特率)
PROTOCOL    = 2.0               # Dynamixel Protocol 2.0

# Motor IDs (1-indexed, set each motor via Wizard if needed)
# IDs 1-6: UR5e joint motors  |  ID 7: Gripper signal motor
MOTOR_IDS   = [1, 2, 3, 4, 5, 6, 7]

# Motor model / resolution
# XL330 / XC330: 4096 steps per revolution (360°)
# XL430 / XC430: 4096 steps per revolution (360°)
# XM430 / XM540: 4096 steps per revolution (360°)
DXL_RESOLUTION = 4096  # ticks per full revolution (360°)
DXL_UNIT = 2 * np.pi / DXL_RESOLUTION  # radians per tick

# Operating mode: 1=velocity, 3=position, 4=extended position, 5=pwm
# GELLO motors are typically in position or extended position mode (4)
# Set to 0 to skip setting mode
OPERATING_MODE = 4  # Extended position (multi-turn, 0-360°)

# Joint direction and offset calibration
# After connecting, move GELLO to zero pose and adjust these
JOINT_DIRECTIONS = [1, 1, -1, 1, 1, 1, 1]      # 1 or -1; motor 7 = gripper; J4 已修正方向
JOINT_OFFSETS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # radians; offsets in teleop

# ── Control Table Addresses (Protocol 2.0) ─────────────────────────
# These are standard for most Dynamixel X-series motors
ADDR_TORQUE_ENABLE      = 64
ADDR_OPERATING_MODE     = 11
ADDR_PRESENT_POSITION   = 132
ADDR_PRESENT_VELOCITY   = 128
ADDR_PRESENT_CURRENT    = 126
ADDR_GOAL_POSITION      = 116
ADDR_GOAL_PWM           = 100

LEN_PRESENT_POSITION = 4


class GelloArm:
    """Driver for reading joint positions from a GELLO arm."""

    def __init__(self, port=DEVICE_PORT, baudrate=BAUDRATE, motor_ids=None):
        self.port = port
        self.baudrate = baudrate
        self.motor_ids = motor_ids or MOTOR_IDS
        self.num_joints = len(self.motor_ids)

        self.port_handler = PortHandler(port)
        self.packet_handler = PacketHandler(PROTOCOL)

        self._group_sync_read = GroupSyncRead(
            self.port_handler, self.packet_handler,
            ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION
        )

    # ── Connection ──────────────────────────────────────────────────

    def connect(self):
        """Open serial port and set baudrate."""
        if not self.port_handler.openPort():
            raise ConnectionError(f"Failed to open port {self.port}")
        if not self.port_handler.setBaudRate(self.baudrate):
            raise ConnectionError(f"Failed to set baudrate {self.baudrate}")
        print(f"[GELLO] Connected: {self.port} @ {self.baudrate} bps")

    def disconnect(self):
        self.port_handler.closePort()
        print("[GELLO] Disconnected")

    # ── Torque Control ──────────────────────────────────────────────

    def torque_enable(self, motor_ids=None):
        """Enable torque for specified motors (or all)."""
        for dxl_id in (motor_ids or self.motor_ids):
            result, error = self.packet_handler.write1ByteTxRx(
                self.port_handler, dxl_id, ADDR_TORQUE_ENABLE, 1)
            if result != COMM_SUCCESS:
                print(f"  [!] ID {dxl_id} torque enable failed: {self.packet_handler.getTxRxResult(result)}")
            elif error != 0:
                print(f"  [!] ID {dxl_id} torque error: {self.packet_handler.getRxPacketError(error)}")

    def torque_disable(self, motor_ids=None):
        """Disable torque (free-spin) for specified motors (or all)."""
        for dxl_id in (motor_ids or self.motor_ids):
            self.packet_handler.write1ByteTxRx(
                self.port_handler, dxl_id, ADDR_TORQUE_ENABLE, 0)

    # ── Operating Mode ──────────────────────────────────────────────

    def set_operating_mode(self, mode=OPERATING_MODE, motor_ids=None):
        """Set operating mode for motors.
        Modes: 1=velocity, 3=position, 4=extended position, 5=PWM, 16=torque.
        """
        for dxl_id in (motor_ids or self.motor_ids):
            self.packet_handler.write1ByteTxRx(
                self.port_handler, dxl_id, ADDR_OPERATING_MODE, mode)
        print(f"[GELLO] Operating mode set to {mode}")

    # ── Position Reading ────────────────────────────────────────────

    def read_positions_raw(self):
        """Read raw encoder ticks from all motors. Returns list of ints.

        Reuses the GroupSyncRead object across calls — only clears and
        re-adds params each time to avoid allocation overhead.
        """
        grp = self._group_sync_read
        grp.clearParam()
        for dxl_id in self.motor_ids:
            grp.addParam(dxl_id)

        result = grp.txRxPacket()
        if result != COMM_SUCCESS:
            print(f"  [!] Sync read failed: {self.packet_handler.getTxRxResult(result)}")
            return None

        positions = []
        for dxl_id in self.motor_ids:
            if grp.isAvailable(dxl_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION):
                pos = grp.getData(dxl_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
                # Convert unsigned 32-bit to signed (for multi-turn)
                if pos > 0x7FFFFFFF:
                    pos -= 0x100000000
                positions.append(pos)
            else:
                print(f"  [!] ID {dxl_id} not available")
                positions.append(0)
        return positions

    def read_joint_angles(self):
        """Read joint angles in radians with calibration applied, normalized to [-pi, pi]."""
        raw = self.read_positions_raw()
        if raw is None:
            return None
        angles = np.array(raw, dtype=np.float64) * DXL_UNIT
        angles = angles * np.array(JOINT_DIRECTIONS) + np.array(JOINT_OFFSETS)
        # Normalize to [-pi, pi]
        angles = np.arctan2(np.sin(angles), np.cos(angles))
        return angles

    # ── Scan ────────────────────────────────────────────────────────

    def ping(self, motor_id):
        """Ping a motor to check if it responds."""
        model_number, result, error = self.packet_handler.ping(self.port_handler, motor_id)
        return result == COMM_SUCCESS

    def scan_bus(self, id_range=range(1, 13)):
        """Scan for motors on the bus."""
        found = []
        for dxl_id in id_range:
            model_number, result, error = self.packet_handler.ping(self.port_handler, dxl_id)
            if result == COMM_SUCCESS:
                found.append(dxl_id)
        return found


# ── Self-test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    arm = GelloArm()
    arm.connect()

    # Scan motors
    ids = arm.scan_bus()
    print(f"[GELLO] Found motors: {ids}")

    # Set mode to extended position (no torque needed for reading)
    if OPERATING_MODE:
        arm.torque_disable()
        arm.set_operating_mode(OPERATING_MODE)

    # Read loop
    print("[GELLO] Reading joint angles (Ctrl+C to stop)...")
    try:
        while True:
            angles = arm.read_joint_angles()
            if angles is not None:
                deg = np.degrees(angles)
                print("  Joints (deg):", " ".join(f"{d:7.1f}" for d in deg))
    except KeyboardInterrupt:
        print("\n[GELLO] Stopped.")
    finally:
        arm.disconnect()
