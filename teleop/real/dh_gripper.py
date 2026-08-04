"""DH (Dahuan) AG-100 gripper driver — Modbus-RTU over serial.

Hand-rolled Modbus on top of pyserial rather than pulling in pymodbus: the
protocol surface used here is two function codes (0x03 read, 0x06 write) on
seven registers, and the smolvla_ur5e environment already has pyserial.

Register addresses come from the DH Robotics common map shared by the
AG-95 / AG-100 / PGC series. They could NOT be cross-checked against a
vendor driver locally — ur_ws contains only compiled artifacts, no source.
Verify against hardware before trusting a teleop session:

    python -m teleop.real.dh_gripper --selftest

If an address is wrong, correct it in config.py; the logic here does not
change.

Threading: writes run on a background thread at GRIPPER_UPDATE_RATE (10 Hz).
A Modbus round trip is roughly 5 ms, which inside the 100 Hz joint loop
would cost half the control rate. The teleop loop only ever sets a target.
"""

import struct
import threading
import time

import numpy as np

try:
    from . import config
except ImportError:
    import config


def crc16_modbus(data):
    """Modbus RTU CRC-16 (poly 0xA001, init 0xFFFF), returned little-endian."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return struct.pack("<H", crc)


class DHGripper:
    """AG-100 two-finger gripper over Modbus-RTU.

    Position convention on the wire is 0 = closed, 1000 = open. Note this is
    the opposite of the Robotiq 2F-85 actuator used in simulation, where
    ctrl=0 is open and ctrl=255 is closed. The conversion lives in
    ctrl_255_to_position() so the inversion is stated in exactly one place.
    """

    def __init__(self, port=config.GRIPPER_PORT,
                 baudrate=config.GRIPPER_BAUDRATE,
                 slave_id=config.GRIPPER_SLAVE_ID,
                 timeout=config.GRIPPER_TIMEOUT):
        self.port = port
        self.baudrate = baudrate
        self.slave_id = slave_id
        self.timeout = timeout

        self.serial = None
        self.connected = False

        self._io_lock = threading.Lock()      # serializes bus access
        self._thread = None
        self._stop_event = threading.Event()
        self._target_position = config.GRIPPER_POS_MAX   # start open
        self._target_lock = threading.Lock()
        self._last_written = None

        self.write_count = 0
        self.error_count = 0

    # ── Modbus primitives ────────────────────────────────────────

    def _transact(self, request, expected_length):
        """Send a framed request and read a fixed-length reply.

        Returns the reply without its CRC, or None on timeout / CRC error /
        Modbus exception. Never raises: a dropped gripper frame must not
        take down a teleop session that is holding a real arm in the air.
        """
        if self.serial is None:
            return None
        frame = request + crc16_modbus(request)
        with self._io_lock:
            try:
                self.serial.reset_input_buffer()
                self.serial.write(frame)
                reply = self.serial.read(expected_length)
            except Exception as exc:
                self.error_count += 1
                print(f"[Gripper] serial error: {exc}")
                return None

        if len(reply) != expected_length:
            self.error_count += 1
            return None
        if crc16_modbus(reply[:-2]) != reply[-2:]:
            self.error_count += 1
            return None
        # Modbus signals an exception by setting the high bit of the code.
        if reply[1] & 0x80:
            self.error_count += 1
            print(f"[Gripper] Modbus exception code {reply[2]} "
                  f"on function 0x{reply[1] & 0x7F:02X}")
            return None
        return reply[:-2]

    def write_register(self, address, value):
        """Write one holding register (function 0x06). Returns True on ack."""
        request = struct.pack(">BBHH", self.slave_id, 0x06, address,
                              int(value) & 0xFFFF)
        # Echo of the request: addr, fn, register, value, CRC = 8 bytes
        reply = self._transact(request, 8)
        if reply is None:
            return False
        if reply != request:
            self.error_count += 1
            return False
        self.write_count += 1
        return True

    def read_register(self, address):
        """Read one holding register (function 0x03). Returns int or None."""
        request = struct.pack(">BBHH", self.slave_id, 0x03, address, 1)
        # addr, fn, byte_count, hi, lo, CRC = 7 bytes
        reply = self._transact(request, 7)
        if reply is None or len(reply) < 5:
            return None
        return struct.unpack(">H", reply[3:5])[0]

    # ── Connection ───────────────────────────────────────────────

    def connect(self, initialize=True, wait_for_init=True, configure=True):
        """Open the serial port and optionally configure / initialize it.

        Raises:
            ImportError: pyserial missing
            ConnectionError: port cannot be opened, or the gripper does not
                answer a register read
        """
        try:
            import serial
        except ImportError as exc:
            raise ImportError(
                f"pyserial is not installed ({exc}). Real gripper control "
                "requires the 'smolvla_ur5e' conda env."
            ) from exc

        try:
            self.serial = serial.Serial(
                port=self.port, baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE, timeout=self.timeout,
                write_timeout=self.timeout)
        except Exception as exc:
            raise ConnectionError(
                f"Cannot open gripper port {self.port}: {exc}. "
                f"If the device is missing, check it is plugged in and that "
                f"the udev alias exists (see 硬件清单.md); both the GELLO "
                f"adapter and the gripper are FTDI FT232R, so raw ttyUSB "
                f"numbers are not stable."
            ) from exc

        time.sleep(0.1)   # let the FTDI adapter settle before the first frame

        status = self.read_register(config.REG_INIT_STATUS)
        if status is None:
            self.serial.close()
            self.serial = None
            raise ConnectionError(
                f"Gripper on {self.port} did not answer a read of register "
                f"0x{config.REG_INIT_STATUS:04X}. Check the slave ID "
                f"(configured {self.slave_id}), the baud rate "
                f"(configured {self.baudrate}), and wiring. The register "
                f"map in config.py is unverified against this unit — see "
                f"the module docstring."
            )

        self.connected = True
        print(f"[Gripper] Connected: {self.port} @ {self.baudrate} bps, "
              f"slave {self.slave_id}, init_status={status}")

        if initialize and status != 1:
            self.initialize(wait=wait_for_init)

        # Diagnostics must be able to open the Modbus bus without changing
        # *any* holding register.  Keep configuration enabled for normal
        # teleop, but make it an explicit opt-out for check_hardware.
        if configure:
            self.set_force(config.GRIPPER_DEFAULT_FORCE)
            self.set_speed(config.GRIPPER_DEFAULT_SPEED)
        return True

    def disconnect(self):
        """Stop the writer thread and close the port. Safe to call twice."""
        self.stop_thread()
        if self.serial is not None:
            try:
                self.serial.close()
            except Exception:
                pass
            self.serial = None
        if self.connected:
            print(f"[Gripper] Disconnected "
                  f"(writes={self.write_count}, errors={self.error_count})")
        self.connected = False

    # ── Configuration ────────────────────────────────────────────

    def initialize(self, wait=True, timeout=15.0):
        """Run the calibration sweep. The gripper fully opens and closes.

        Required once after power-on before position commands are honoured.
        """
        print("[Gripper] Initializing (the fingers will sweep) ...")
        if not self.write_register(config.REG_INITIALIZE, 1):
            print("[Gripper] Initialize command was not acknowledged")
            return False
        if not wait:
            return True

        deadline = time.time() + timeout
        while time.time() < deadline:
            time.sleep(0.3)
            status = self.read_register(config.REG_INIT_STATUS)
            if status == 1:
                print("[Gripper] Initialized")
                return True
        print(f"[Gripper] Initialization did not report done within {timeout}s")
        return False

    def set_force(self, percent):
        """Grip force, 20-100 %."""
        value = int(np.clip(percent, 20, 100))
        return self.write_register(config.REG_FORCE, value)

    def set_speed(self, percent):
        """Motion speed, 1-100 %."""
        value = int(np.clip(percent, 1, 100))
        return self.write_register(config.REG_SPEED, value)

    # ── Position ─────────────────────────────────────────────────

    @staticmethod
    def ctrl_255_to_position(ctrl):
        """Convert a Robotiq-style 0-255 command to an AG-100 0-1000 position.

        The two conventions are inverted:
            Robotiq 2F-85 (sim):  ctrl 0 = open,    ctrl 255 = closed
            DH AG-100 (real):     pos 1000 = open,  pos 0 = closed

        Keeping the inversion here means the teleop loop can carry a single
        0-255 gripper command for both backends.
        """
        frac_closed = float(np.clip(ctrl, 0.0, 255.0)) / 255.0
        return int(round((1.0 - frac_closed) * config.GRIPPER_POS_MAX))

    def set_position(self, position):
        """Queue a target and report whether the writer has acknowledged it."""
        target = int(np.clip(position, config.GRIPPER_POS_MIN,
                             config.GRIPPER_POS_MAX))
        with self._target_lock:
            self._target_position = target
            return self._last_written == target

    def set_from_ctrl_255(self, ctrl):
        """Queue a Robotiq-style target; return True after its Modbus ack."""
        return self.set_position(self.ctrl_255_to_position(ctrl))

    def write_position_now(self, position):
        """Write a position synchronously, bypassing the writer thread."""
        value = int(np.clip(position, config.GRIPPER_POS_MIN,
                            config.GRIPPER_POS_MAX))
        return self.write_register(config.REG_POSITION, value)

    def get_position(self):
        """Measured position (0-1000), or None if the read failed."""
        return self.read_register(config.REG_POSITION_FB)

    def get_grip_status(self):
        """Grip state: 0 moving, 1 at target, 2 gripping, 3 dropped."""
        return self.read_register(config.REG_GRIP_STATUS)

    # ── Background writer ────────────────────────────────────────

    def start_thread(self, rate=config.GRIPPER_UPDATE_RATE):
        """Start the background writer at `rate` Hz.

        Only writes when the target has changed, so a stationary gripper
        costs no bus traffic.
        """
        if self._thread is not None:
            return
        self._stop_event.clear()

        def loop():
            period = 1.0 / rate
            while not self._stop_event.is_set():
                with self._target_lock:
                    target = self._target_position
                    last_written = self._last_written
                if target != last_written:
                    if self.write_position_now(target):
                        with self._target_lock:
                            self._last_written = target
                self._stop_event.wait(period)

        self._thread = threading.Thread(target=loop, daemon=True,
                                        name="dh-gripper-writer")
        self._thread.start()
        print(f"[Gripper] Writer thread started @ {rate:.0f} Hz")

    def stop_thread(self):
        """Stop the background writer and wait for it to exit."""
        if self._thread is None:
            return
        self._stop_event.set()
        self._thread.join(timeout=1.0)
        self._thread = None

    # ── Context manager ──────────────────────────────────────────

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.disconnect()
        return False


# ── Selftest ───────────────────────────────────────────────────────
# python -m teleop.real.dh_gripper --selftest
#
# Part A runs with no hardware (CRC, frame construction, conversions).
# Part B needs the gripper plugged in and MOVES THE FINGERS.

def _selftest_offline():
    """Protocol-level checks that need no device."""
    passed, failed = [], []

    def check(name, cond, detail=""):
        (passed if cond else failed).append(name)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
              + (f" — {detail}" if detail else ""))

    print("\n[A1] Modbus CRC-16")
    # Reference vector from the Modbus spec: 01 03 00 00 00 01 → CRC 84 0A
    got = crc16_modbus(bytes([0x01, 0x03, 0x00, 0x00, 0x00, 0x01]))
    check("known CRC vector", got == bytes([0x84, 0x0A]), got.hex())
    check("CRC is 2 bytes", len(crc16_modbus(b"\x01\x06\x01\x03\x03\xe8")) == 2)

    print("\n[A2] ctrl 0-255 → position 0-1000 (inverted conventions)")
    # Robotiq ctrl 0 = open → AG-100 1000 = open
    check("ctrl=0 (sim open) → 1000 (real open)",
          DHGripper.ctrl_255_to_position(0) == 1000,
          str(DHGripper.ctrl_255_to_position(0)))
    check("ctrl=255 (sim closed) → 0 (real closed)",
          DHGripper.ctrl_255_to_position(255) == 0,
          str(DHGripper.ctrl_255_to_position(255)))
    mid = DHGripper.ctrl_255_to_position(127.5)
    check("ctrl=127.5 → 500", mid == 500, str(mid))
    check("out-of-range ctrl is clamped",
          DHGripper.ctrl_255_to_position(-50) == 1000
          and DHGripper.ctrl_255_to_position(999) == 0)
    check("monotonic decreasing in ctrl",
          all(DHGripper.ctrl_255_to_position(c)
              >= DHGripper.ctrl_255_to_position(c + 5)
              for c in range(0, 250, 5)))

    print("\n[A3] GELLO J6 → gripper command chain")
    # Same endpoints the simulation uses (TECHNICAL_REFERENCE §2.6)
    j6_open, j6_closed = 27.9, -34.9

    def j6_to_ctrl(j6_deg):
        raw = (j6_open - j6_deg) / (j6_open - j6_closed) * 255.0
        return float(np.clip(raw, 0.0, 255.0))

    check("J6 at open endpoint → real position 1000",
          DHGripper.ctrl_255_to_position(j6_to_ctrl(j6_open)) == 1000,
          f"ctrl={j6_to_ctrl(j6_open):.1f}")
    check("J6 at closed endpoint → real position 0",
          DHGripper.ctrl_255_to_position(j6_to_ctrl(j6_closed)) == 0,
          f"ctrl={j6_to_ctrl(j6_closed):.1f}")
    check("J6 beyond open endpoint stays fully open",
          DHGripper.ctrl_255_to_position(j6_to_ctrl(j6_open + 20)) == 1000)
    check("J6 beyond closed endpoint stays fully closed",
          DHGripper.ctrl_255_to_position(j6_to_ctrl(j6_closed - 20)) == 0)

    print("\n[A4] request frame construction")
    g = DHGripper.__new__(DHGripper)   # no serial port needed
    g.slave_id = 1
    frame = struct.pack(">BBHH", 1, 0x06, config.REG_POSITION, 500)
    full = frame + crc16_modbus(frame)
    check("write frame is 8 bytes", len(full) == 8, full.hex())
    check("write frame targets the position register",
          full[2:4] == struct.pack(">H", config.REG_POSITION))
    read_frame = struct.pack(">BBHH", 1, 0x03, config.REG_POSITION_FB, 1)
    check("read frame is 8 bytes",
          len(read_frame + crc16_modbus(read_frame)) == 8)

    print("\n[A4b] function 0x06 acknowledgement validation")

    class FixedReplySerial:
        def __init__(self, payload):
            self.reply = payload + crc16_modbus(payload)
            self.write_attempted = threading.Event()

        def reset_input_buffer(self):
            pass

        def write(self, _frame):
            self.write_attempted.set()

        def read(self, _expected_length):
            return self.reply

    write_address = config.REG_POSITION
    write_value = 500
    valid_payload = struct.pack(">BBHH", 1, 0x06, write_address, write_value)
    mismatch_payloads = [
        ("slave", struct.pack(">BBHH", 2, 0x06,
                              write_address, write_value)),
        ("function", struct.pack(">BBHH", 1, 0x03,
                                 write_address, write_value)),
        ("register", struct.pack(">BBHH", 1, 0x06,
                                 write_address + 1, write_value)),
        ("value", struct.pack(">BBHH", 1, 0x06,
                              write_address, write_value + 1)),
    ]

    for field, payload in mismatch_payloads:
        g = DHGripper(slave_id=1)
        g.serial = FixedReplySerial(payload)
        acknowledged = g.write_register(write_address, write_value)
        check(f"CRC-valid reply with mismatched {field} is rejected",
              acknowledged is False)
        check(f"mismatched {field} counts as one protocol error",
              g.error_count == 1, f"errors={g.error_count}")
        check(f"mismatched {field} does not count as a write",
              g.write_count == 0, f"writes={g.write_count}")

    g = DHGripper(slave_id=1)
    g.serial = FixedReplySerial(valid_payload)
    acknowledged = g.write_register(write_address, write_value)
    check("exact function 0x06 echo is acknowledged", acknowledged is True)
    check("exact echo counts as one write with no error",
          g.write_count == 1 and g.error_count == 0,
          f"writes={g.write_count}, errors={g.error_count}")

    print("\n[A5] target clamping without a device")
    g = DHGripper.__new__(DHGripper)
    g._target_lock = threading.Lock()
    g._target_position = 0
    g._last_written = None
    g.set_position(5000)
    check("above range clamps to 1000", g._target_position == 1000)
    g.set_position(-99)
    check("below range clamps to 0", g._target_position == 0)

    print("\n[A6] read-only connection contract")
    import inspect
    check("connect exposes configure=False for diagnostics",
          "configure" in inspect.signature(DHGripper.connect).parameters)

    print("\n[A7] background-writer acknowledgement contract")
    failed_write = threading.Event()
    g = DHGripper()
    g.set_from_ctrl_255(255.0)

    def reject_position(_position):
        failed_write.set()
        return False

    g.write_position_now = reject_position
    g.start_thread(rate=1000.0)
    attempted = failed_write.wait(timeout=0.2)
    failed_ack = g.set_from_ctrl_255(255.0)
    g.stop_thread()
    check("background writer attempted the rejected write", attempted)
    check("failed Modbus write is not acknowledged", failed_ack is False)

    g = DHGripper()
    g.set_from_ctrl_255(255.0)

    def accept_position(_position):
        return True

    g.write_position_now = accept_position
    g.start_thread(rate=1000.0)
    deadline = time.time() + 0.2
    acknowledged = False
    while not acknowledged and time.time() < deadline:
        acknowledged = g.set_from_ctrl_255(255.0)
        time.sleep(0.001)
    g.stop_thread()
    check("successful Modbus write is acknowledged", acknowledged is True)

    print("\n[A7b] mismatched echo cannot advance writer acknowledgement")
    g = DHGripper(slave_id=1)
    mismatched_value = struct.pack(
        ">BBHH", 1, 0x06, config.REG_POSITION, 1)
    serial = FixedReplySerial(mismatched_value)
    g.serial = serial
    g.set_from_ctrl_255(255.0)
    g.start_thread(rate=1000.0)
    attempted = serial.write_attempted.wait(timeout=0.2)
    deadline = time.time() + 0.2
    while (g._last_written is None and g.error_count == 0
           and time.time() < deadline):
        time.sleep(0.001)
    mismatched_ack = g.set_from_ctrl_255(255.0)
    g.stop_thread()
    check("background writer received the CRC-valid mismatched echo", attempted)
    check("mismatched echo is not reported acknowledged",
          mismatched_ack is False)
    check("mismatched echo leaves last-written acknowledgement unchanged",
          g._last_written is None, f"last_written={g._last_written}")

    return passed, failed


def _selftest_live(port):
    """Live checks. MOVES THE GRIPPER."""
    passed, failed = [], []

    def check(name, cond, detail=""):
        (passed if cond else failed).append(name)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
              + (f" — {detail}" if detail else ""))

    print(f"\n[B] live checks on {port}")
    g = DHGripper(port=port)
    try:
        g.connect(initialize=True, wait_for_init=True)
    except (ImportError, ConnectionError) as exc:
        print(f"  [SKIP] cannot connect: {exc}")
        return passed, failed

    try:
        status = g.read_register(config.REG_INIT_STATUS)
        check(f"read init status (0x{config.REG_INIT_STATUS:04X})",
              status is not None, f"value={status}")
        check("init status reports initialized", status == 1, f"value={status}")

        print("\n  moving to fully open (1000) ...")
        check("write open acknowledged", g.write_position_now(1000))
        time.sleep(1.5)
        pos_open = g.get_position()
        check(f"position feedback readable "
              f"(0x{config.REG_POSITION_FB:04X})",
              pos_open is not None, f"value={pos_open}")
        check("open feedback is near 1000",
              pos_open is not None and pos_open > 900, f"value={pos_open}")

        print("\n  moving to fully closed (0) ...")
        check("write closed acknowledged", g.write_position_now(0))
        time.sleep(1.5)
        pos_closed = g.get_position()
        check("closed feedback is near 0",
              pos_closed is not None and pos_closed < 100,
              f"value={pos_closed}")
        check("feedback actually changed between open and closed",
              pos_open is not None and pos_closed is not None
              and abs(pos_open - pos_closed) > 500,
              f"{pos_open} → {pos_closed}")

        grip = g.get_grip_status()
        check(f"grip status readable (0x{config.REG_GRIP_STATUS:04X})",
              grip is not None, f"value={grip} "
              f"(0 moving, 1 at target, 2 gripping, 3 dropped)")

        print("\n  restoring to open ...")
        g.write_position_now(1000)
        time.sleep(1.0)

        check("no Modbus errors during the sweep", g.error_count == 0,
              f"errors={g.error_count}, writes={g.write_count}")
    finally:
        g.disconnect()

    return passed, failed


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="DH AG-100 gripper driver selftest")
    parser.add_argument("--selftest", action="store_true",
                        help="run offline checks, then live checks if the "
                             "device is present")
    parser.add_argument("--offline-only", action="store_true",
                        help="skip the live checks even if the device exists")
    parser.add_argument("--port", default=config.GRIPPER_PORT)
    args = parser.parse_args()

    if not args.selftest:
        print(__doc__)
        print("Run with --selftest to verify against hardware.")
        sys.exit(0)

    import os

    print("=" * 62)
    print("  DH AG-100 gripper selftest")
    print("=" * 62)
    print(f"  port          = {args.port}")
    print(f"  baudrate      = {config.GRIPPER_BAUDRATE}")
    print(f"  slave id      = {config.GRIPPER_SLAVE_ID}")
    print(f"  position reg  = 0x{config.REG_POSITION:04X}")
    print("\n  NOTE: the register map is unverified against this unit.")
    print("        If a live check fails, fix the address in config.py.")

    all_passed, all_failed = _selftest_offline()

    if args.offline_only:
        print("\n  [B] live checks skipped (--offline-only)")
    elif not os.path.exists(args.port):
        print(f"\n  [B] live checks skipped — {args.port} does not exist")
        print("      Plug in the gripper and re-run to verify the "
              "register map.")
    else:
        print("\n" + "!" * 62)
        print("  The live checks MOVE THE GRIPPER (full open/close sweep).")
        print("  Clear the fingers before continuing.")
        print("!" * 62)
        try:
            input("  Press Enter to continue, Ctrl+C to skip: ")
        except KeyboardInterrupt:
            print("\n  [B] live checks skipped by operator")
        else:
            p, f = _selftest_live(args.port)
            all_passed += p
            all_failed += f

    print("\n" + "=" * 62)
    print(f"  {len(all_passed)} passed, {len(all_failed)} failed")
    for name in all_failed:
        print(f"    FAILED: {name}")
    print("=" * 62)
    sys.exit(1 if all_failed else 0)
