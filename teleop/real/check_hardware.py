"""Read-only hardware diagnostics. Commands no motion, ever.

Run this before any real-hardware teleop session:

    python -m teleop.real.check_hardware

Checks, in the order a failure would block you:

    1. environment    conda env has rtde / dynamixel_sdk / pyserial / mujoco
    2. network        host route, UR5e ping, dashboard + RTDE ports
    3. robot state    robotmode, safetymode, remote control, measured q
    4. convention     MuJoCo FK vs RTDE getActualTCPPose  ← the open question
    5. GELLO          serial alias, motor bus scan, measured read rate
    6. gripper        serial alias present, register read

Exit code 0 means every check that could run passed. Checks that cannot run
because hardware is absent are reported as SKIP, never as PASS.
"""

import os
import socket
import subprocess
import sys
import time

import numpy as np

try:
    from . import config
except ImportError:
    import config


class Report:
    """Collects check outcomes so the summary can distinguish skip from pass."""

    def __init__(self):
        self.results = []

    def ok(self, name, detail=""):
        self.results.append(("PASS", name, detail))
        print(f"  [PASS] {name}" + (f" — {detail}" if detail else ""))

    def fail(self, name, detail="", remedy=""):
        self.results.append(("FAIL", name, detail))
        print(f"  [FAIL] {name}" + (f" — {detail}" if detail else ""))
        if remedy:
            print(f"         → {remedy}")

    def skip(self, name, detail=""):
        self.results.append(("SKIP", name, detail))
        print(f"  [SKIP] {name}" + (f" — {detail}" if detail else ""))

    def warn(self, name, detail=""):
        self.results.append(("WARN", name, detail))
        print(f"  [WARN] {name}" + (f" — {detail}" if detail else ""))

    def count(self, kind):
        return sum(1 for k, _, _ in self.results if k == kind)


def check_environment(rep):
    print("\n[1] Python environment")
    print(f"  interpreter: {sys.executable}")

    required = {
        "rtde_control": "UR5e control (ur_rtde)",
        "rtde_receive": "UR5e state (ur_rtde)",
        "dashboard_client": "robot mode queries (ur_rtde)",
        "dynamixel_sdk": "GELLO motors",
        "serial": "DH gripper Modbus-RTU (pyserial)",
        "mujoco": "kinematics + visualisation",
        "numpy": "everything",
    }
    import importlib

    for module, purpose in required.items():
        try:
            mod = importlib.import_module(module)
            version = getattr(mod, "__version__", "")
            detail = f"{version} — {purpose}" if version else purpose
            rep.ok(f"{module} importable", detail)
        except ImportError:
            rep.fail(f"{module} importable", purpose,
                     remedy="conda activate smolvla_ur5e")


def check_network(rep):
    print("\n[2] Network")

    # Local addresses, to catch the "no route to the robot subnet" case.
    addrs = []
    try:
        import subprocess

        out = subprocess.run(["ip", "-brief", "addr"], capture_output=True,
                             text=True, timeout=5).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[1] == "UP":
                addrs.append((parts[0], parts[2]))
        print(f"  interfaces up: "
              + (", ".join(f"{n} {a}" for n, a in addrs) or "none"))
    except Exception as exc:
        print(f"  could not list interfaces: {exc}")

    robot_prefix = ".".join(config.UR5E_IP.split(".")[:3])
    same_subnet = [n for n, a in addrs if a.startswith(robot_prefix + ".")]
    if same_subnet:
        rep.ok(f"host has an address on {robot_prefix}.0/24",
               ", ".join(same_subnet))
    else:
        rep.fail(f"host has an address on {robot_prefix}.0/24",
                 f"no UP interface on the robot's subnet",
                 remedy=f"connect the ethernet cable and configure the NIC, "
                        f"e.g. sudo ip addr add {robot_prefix}.100/24 dev "
                        f"<iface> && sudo ip link set <iface> up")

    # ICMP first: it distinguishes "host down" from "port closed".
    import subprocess

    try:
        rc = subprocess.run(["ping", "-c", "1", "-W", "1", config.UR5E_IP],
                            capture_output=True, timeout=5).returncode
        if rc == 0:
            rep.ok(f"UR5e {config.UR5E_IP} responds to ping")
        else:
            rep.fail(f"UR5e {config.UR5E_IP} responds to ping",
                     "no reply",
                     remedy="check the robot is powered on, the cable is "
                            "seated, and the IP matches the teach pendant "
                            "(Settings → System → Network)")
    except Exception as exc:
        rep.skip(f"ping {config.UR5E_IP}", str(exc))

    for port, label in ((config.PORT_DASHBOARD, "dashboard"),
                        (config.PORT_RTDE, "RTDE")):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(config.CONNECT_TIMEOUT)
        try:
            sock.connect((config.UR5E_IP, port))
            rep.ok(f"port {port} ({label}) open")
        except (OSError, socket.timeout) as exc:
            rep.fail(f"port {port} ({label}) open", str(exc))
        finally:
            sock.close()


def check_robot_state(rep):
    """Dashboard + RTDE state. Returns measured q, or None."""
    print("\n[3] Robot state")

    from .ur5e_rtde import probe_tcp

    if not probe_tcp(config.UR5E_IP, config.PORT_RTDE):
        rep.skip("robot state queries", "RTDE port unreachable")
        return None

    try:
        import dashboard_client
        import rtde_receive
    except ImportError as exc:
        rep.skip("robot state queries", f"ur_rtde missing: {exc}")
        return None

    dash = None
    try:
        dash = dashboard_client.DashboardClient(config.UR5E_IP)
        dash.connect()
        model = dash.getRobotModel()
        serial_no = dash.getSerialNumber()
        version = dash.polyscopeVersion()
        mode = dash.robotmode()
        safety = dash.safetymode()

        rep.ok("dashboard connected", f"{model} sn={serial_no} {version}")

        if "RUNNING" in mode.upper():
            rep.ok("robotmode", mode)
        else:
            rep.fail("robotmode", mode,
                     remedy="power on the arm and release the brakes "
                            "(teach pendant → Initialize → Start)")

        if "NORMAL" in safety.upper():
            rep.ok("safetymode", safety)
        else:
            rep.fail("safetymode", safety,
                     remedy="clear the protective / emergency stop")

        try:
            if dash.isInRemoteControl():
                rep.ok("remote control enabled")
            else:
                rep.fail("remote control enabled", "robot is in Local mode",
                         remedy="teach pendant, top-right dropdown: "
                                "Local → Remote Control")
        except Exception as exc:
            rep.skip("remote control enabled", str(exc))
    except Exception as exc:
        rep.fail("dashboard connected", str(exc))
    finally:
        if dash is not None:
            try:
                dash.disconnect()
            except Exception:
                pass

    # RTDE receive is read-only — safe here. RTDEControlInterface is not
    # created at all, because it uploads a control script.
    try:
        recv = rtde_receive.RTDEReceiveInterface(config.UR5E_IP)
        q = np.asarray(recv.getActualQ(), dtype=np.float64)
        tcp = np.asarray(recv.getActualTCPPose(), dtype=np.float64)
        mode = recv.getRobotMode()
        safety = recv.getSafetyMode()

        rep.ok("RTDE receive interface",
               f"mode={config.ROBOT_MODE_NAMES.get(mode, mode)} "
               f"safety={config.SAFETY_MODE_NAMES.get(safety, safety)}")
        print(f"    measured q (deg): "
              f"{' '.join(f'{np.degrees(v):7.2f}' for v in q)}")
        print(f"    measured TCP:     "
              f"x={tcp[0]:+.4f} y={tcp[1]:+.4f} z={tcp[2]:+.4f}")

        within = np.all(q >= config.JOINT_LIMITS_LOWER) and \
            np.all(q <= config.JOINT_LIMITS_UPPER)
        if within:
            rep.ok("current pose inside software joint limits")
        else:
            rep.warn("current pose inside software joint limits",
                     f"±{np.degrees(config.JOINT_LIMITS_UPPER[0]):.0f}° — "
                     f"move the arm inside the limits before engaging")

        if tcp[2] >= config.MIN_TCP_HEIGHT:
            rep.ok("current TCP above the floor",
                   f"z={tcp[2] * 100:.1f}cm >= "
                   f"{config.MIN_TCP_HEIGHT * 100:.0f}cm")
        else:
            rep.warn("current TCP above the floor",
                     f"z={tcp[2] * 100:.1f}cm — the filter will veto motion "
                     f"until the tool is raised")

        recv.disconnect()
        return q, tcp
    except Exception as exc:
        rep.fail("RTDE receive interface", str(exc))
        return None


def check_joint_convention(rep, measured):
    """Compare MuJoCo forward kinematics against the robot's own TCP pose.

    This is the one unverified assumption in the port: that the menagerie
    UR5e joint zeros and signs match the real controller's getActualQ().
    A large mismatch means SIM_TO_REAL_SIGN / SIM_TO_REAL_OFFSET need
    setting — never JOINT_OFFSETS, which is paired with UR5E_HOME.
    """
    print("\n[4] Sim ↔ real joint convention")

    if measured is None:
        rep.skip("MuJoCo FK vs RTDE TCP pose", "no robot state available")
        return

    q, tcp = measured

    try:
        import mujoco
    except ImportError as exc:
        rep.skip("MuJoCo FK vs RTDE TCP pose", f"mujoco missing: {exc}")
        return

    script_dir = os.path.dirname(os.path.abspath(__file__))
    scene = os.path.join(script_dir, "..", "..", "scenes",
                         "scene_ur5e_gripper.xml")
    if not os.path.exists(scene):
        rep.skip("MuJoCo FK vs RTDE TCP pose", f"scene not found: {scene}")
        return

    try:
        model = mujoco.MjModel.from_xml_path(scene)
        data = mujoco.MjData(model)

        joint_names = ["shoulder_pan_joint", "shoulder_lift_joint",
                       "elbow_joint", "wrist_1_joint", "wrist_2_joint",
                       "wrist_3_joint"]
        ids = [model.joint(n).qposadr[0] for n in joint_names]

        data.qpos[ids] = q
        mujoco.mj_forward(model, data)

        # Two different "base" frames have to be reconciled here, and getting
        # this wrong reads as a joint-sign fault when nothing is wrong.
        #
        #   menagerie's `base` body  = the URDF `base` frame
        #   RTDE's getActualTCPPose  = the `base_link` frame
        #
        # Those two differ by exactly 180° about Z (a UR convention wart), and
        # the menagerie body carries quat="0 0 0 -1" to encode it. So the full
        # world→base_link rotation is base_rot @ Rz(180°), not base_rot alone.
        # Verified against the analytic UR5e DH FK at the measured pose: with
        # the extra turn the flange agrees to 0.9mm; without it, x and y are
        # mirrored and the comparison is off by ~105cm.
        base_id = model.body("base").id
        base_pos = data.xpos[base_id].copy()
        base_rot = data.xmat[base_id].reshape(3, 3).copy()
        rot_z_180 = np.array([[-1.0, 0.0, 0.0],
                              [0.0, -1.0, 0.0],
                              [0.0, 0.0, 1.0]])
        world_to_base_link = base_rot @ rot_z_180

        site_id = model.site("attachment_site").id
        sim_flange_world = data.site_xpos[site_id].copy()
        sim_flange_base = world_to_base_link.T @ (sim_flange_world - base_pos)

        # The real TCP pose includes whatever tool offset is configured on
        # the robot; the flange is the common reference. Compare both and
        # let the operator judge, rather than asserting a tool offset.
        delta = sim_flange_base - tcp[:3]
        dist = float(np.linalg.norm(delta))

        # A pure tool offset shows up almost entirely along the tool's own
        # approach axis. Separating that from a lateral error tells a
        # configured TCP apart from a genuine convention fault.
        lateral = float(np.linalg.norm(delta[:2]))

        print(f"    MuJoCo flange (base frame): "
              f"x={sim_flange_base[0]:+.4f} y={sim_flange_base[1]:+.4f} "
              f"z={sim_flange_base[2]:+.4f}")
        print(f"    RTDE TCP      (base frame): "
              f"x={tcp[0]:+.4f} y={tcp[1]:+.4f} z={tcp[2]:+.4f}")
        print(f"    difference: {dist * 100:.2f}cm "
              f"({delta[0] * 100:+.2f}, {delta[1] * 100:+.2f}, "
              f"{delta[2] * 100:+.2f}) cm")

        print(f"    lateral (xy) error: {lateral * 100:.2f}cm   "
              f"axial (z): {delta[2] * 100:+.2f}cm")

        if dist < 0.02:
            rep.ok("MuJoCo FK matches RTDE TCP pose",
                   f"{dist * 100:.2f}cm apart — conventions agree, "
                   f"no tool offset configured")
        elif lateral < 0.02 and dist < 0.40:
            # Joint conventions agree: the residual is along the tool axis
            # only, which is what a configured TCP looks like.
            rep.ok("sim ↔ real joint conventions agree",
                   f"lateral error {lateral * 100:.2f}cm; remaining "
                   f"{abs(delta[2]) * 100:.1f}cm is along the tool axis — a "
                   f"TCP offset set on the pendant, not a joint mismatch")
        elif dist < 0.30:
            rep.warn("MuJoCo FK matches RTDE TCP pose",
                     f"{dist * 100:.2f}cm apart with {lateral * 100:.2f}cm "
                     f"lateral — check the pendant's TCP configuration; if it "
                     f"is zero, investigate before engaging")
        else:
            rep.fail("MuJoCo FK matches RTDE TCP pose",
                     f"{dist * 100:.2f}cm apart — too large for a tool "
                     f"offset",
                     remedy="likely a joint sign or zero mismatch. Set "
                            "SIM_TO_REAL_SIGN / SIM_TO_REAL_OFFSET in "
                            "teleop/real/config.py. Do NOT change "
                            "JOINT_OFFSETS.")
    except Exception as exc:
        rep.fail("MuJoCo FK vs RTDE TCP pose", str(exc))


def check_gello(rep):
    print("\n[5] GELLO arm")

    from ..gello_driver import DEVICE_PORT, MOTOR_IDS

    port = DEVICE_PORT
    if os.path.exists(port):
        target = os.path.realpath(port)
        rep.ok(f"serial device {port} exists",
               f"→ {target}" if target != port else "")
    else:
        rep.fail(f"serial device {port} exists", "not found",
                 remedy="plug in the GELLO adapter; the udev alias is in "
                        "/etc/udev/rules.d/99-robot-serial.rules")
        return

    try:
        from ..gello_driver import GelloArm
    except ImportError as exc:
        rep.skip("GELLO bus scan", f"dynamixel_sdk missing: {exc}")
        return

    arm = GelloArm()
    try:
        arm.connect()
    except Exception as exc:
        rep.fail("GELLO connect", str(exc))
        return

    try:
        found = arm.scan_bus()
        expected = set(MOTOR_IDS)
        if expected.issubset(set(found)):
            rep.ok("all expected motors respond", f"IDs {found}")
        else:
            rep.fail("all expected motors respond",
                     f"found {found}, expected {sorted(expected)}",
                     remedy="check power and daisy-chain wiring for the "
                            "missing IDs")

        # Read rate matters: it sets the achievable control frequency.
        n = 100
        t0 = time.time()
        good = 0
        for _ in range(n):
            if arm.read_joint_angles() is not None:
                good += 1
        elapsed = time.time() - t0
        rate = n / elapsed if elapsed > 0 else 0.0

        print(f"    {good}/{n} reads succeeded in {elapsed:.2f}s")
        if good == n:
            rep.ok("all reads succeeded")
        else:
            rep.warn("all reads succeeded", f"{n - good} dropped — the "
                     f"safety filter will hold on each dropout")

        if rate >= config.CONTROL_FREQUENCY:
            rep.ok("read rate sustains the control frequency",
                   f"{rate:.0f} Hz >= {config.CONTROL_FREQUENCY:.0f} Hz")
        else:
            rep.warn("read rate sustains the control frequency",
                     f"{rate:.0f} Hz < {config.CONTROL_FREQUENCY:.0f} Hz — "
                     f"lower CONTROL_FREQUENCY in teleop/real/config.py to "
                     f"about {int(rate * 0.9)} Hz")

        angles = arm.read_joint_angles()
        if angles is not None:
            print(f"    joint angles (deg): "
                  f"{' '.join(f'{np.degrees(a):7.1f}' for a in angles)}")
    finally:
        try:
            arm.disconnect()
        except Exception:
            pass


def check_gripper(rep):
    print("\n[6] DH AG-100 gripper")

    port = config.GRIPPER_PORT
    if not os.path.exists(port):
        rep.skip(f"serial device {port} exists",
                 "not found — plug in the gripper, or run teleop with "
                 "--no-gripper")
        return

    target = os.path.realpath(port)
    rep.ok(f"serial device {port} exists",
           f"→ {target}" if target != port else "")

    try:
        from .dh_gripper import DHGripper
    except ImportError as exc:
        rep.skip("gripper register read", f"pyserial missing: {exc}")
        return

    # Both flags are required for a genuinely read-only check: initialize
    # would move the fingers, while configure would write the force and speed
    # registers even though it does not move immediately.
    grip = DHGripper()
    try:
        grip.connect(initialize=False, configure=False)
    except (ImportError, ConnectionError) as exc:
        rep.fail("gripper responds on the bus", str(exc),
                 remedy="verify the slave ID, baud rate, and the register "
                        "map in teleop/real/config.py "
                        "(see dh_gripper.py docstring)")
        return

    try:
        status = grip.read_register(config.REG_INIT_STATUS)
        if status is None:
            rep.fail("read init status register",
                     f"0x{config.REG_INIT_STATUS:04X} did not answer")
        elif status == 1:
            rep.ok("gripper is initialized", f"status={status}")
        else:
            rep.warn("gripper is initialized",
                     f"status={status} — teleop will run the calibration "
                     f"sweep on connect (the fingers will move)")

        pos = grip.get_position()
        if pos is None:
            rep.fail("read position feedback",
                     f"0x{config.REG_POSITION_FB:04X} did not answer")
        else:
            rep.ok("read position feedback",
                   f"{pos}/1000 ({'open' if pos > 500 else 'closed'})")

        grip_status = grip.get_grip_status()
        if grip_status is None:
            rep.warn("read grip status",
                     f"0x{config.REG_GRIP_STATUS:04X} did not answer")
        else:
            rep.ok("read grip status", f"{grip_status}")
    finally:
        grip.disconnect()


def check_camera(rep):
    """RealSense D435i presence. Read-only: never opens a stream.

    The camera is not in the teleop control path — nothing here can move the
    robot — so every result is a WARN or SKIP at worst. It is checked because
    the scene carries a D435i model and recording depends on it.
    """
    print("\n[7] RealSense D435i")

    # USB enumeration first: it distinguishes "camera unplugged" from "camera
    # present but the Python bindings are missing", which need different fixes.
    try:
        out = subprocess.run(["lsusb"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        rep.skip("D435i on the USB bus", f"lsusb unavailable: {exc}")
        out = ""

    # 8086 is Intel; 0b3a is the D435i product id.
    present = "8086:0b3a" in out or "RealSense" in out
    if out and not present:
        rep.skip("D435i on the USB bus",
                 "not enumerated — plug the camera into a USB 3 port")
        return
    if present:
        rep.ok("D435i on the USB bus", "Intel 8086:0b3a")

        # USB 2 gives 480M and silently caps the frame rate and resolution.
        try:
            tree = subprocess.run(["lsusb", "-t"], capture_output=True,
                                  text=True, timeout=5).stdout
            if "5000M" in tree:
                rep.ok("D435i on a USB 3 port", "5000M link")
            elif "480M" in tree:
                rep.warn("D435i on a USB 3 port",
                         "only a 480M (USB 2) link found — depth resolution "
                         "and frame rate will be capped; move to a USB 3 port")
        except (OSError, subprocess.SubprocessError):
            pass

    try:
        import pyrealsense2  # noqa: F401
    except ImportError:
        rep.skip("pyrealsense2 importable",
                 "not installed in this env — the camera cannot be read from "
                 "Python. Install with: pip install pyrealsense2 "
                 "(not needed for teleop itself)")
        return
    rep.ok("pyrealsense2 importable",
           getattr(pyrealsense2, "__version__", ""))

    # Enumerate devices without starting a pipeline — listing is read-only,
    # streaming would claim the device and is not this script's job.
    try:
        ctx = pyrealsense2.context()
        devices = list(ctx.query_devices())
    except Exception as exc:
        rep.warn("pyrealsense2 sees the device", str(exc))
        return

    if not devices:
        rep.warn("pyrealsense2 sees the device",
                 "USB shows the camera but librealsense enumerates none — "
                 "check the udev rules shipped with librealsense")
        return

    for dev in devices:
        try:
            name = dev.get_info(pyrealsense2.camera_info.name)
            serial = dev.get_info(pyrealsense2.camera_info.serial_number)
            fw = dev.get_info(pyrealsense2.camera_info.firmware_version)
            rep.ok("pyrealsense2 sees the device",
                   f"{name} sn={serial} fw={fw}")
        except Exception as exc:
            rep.warn("pyrealsense2 sees the device", f"info read failed: {exc}")


def main():
    print("=" * 66)
    print("  Real-hardware diagnostics — READ ONLY, commands no motion")
    print("=" * 66)
    print(f"  UR5e            {config.UR5E_IP}")
    print(f"  gripper         {config.GRIPPER_PORT}")
    print(f"  control rate    {config.CONTROL_FREQUENCY:.0f} Hz")

    rep = Report()
    check_environment(rep)
    check_network(rep)
    measured = check_robot_state(rep)
    check_joint_convention(rep, measured)
    check_gello(rep)
    check_gripper(rep)
    check_camera(rep)

    print("\n" + "=" * 66)
    print(f"  {rep.count('PASS')} passed  {rep.count('FAIL')} failed  "
          f"{rep.count('WARN')} warnings  {rep.count('SKIP')} skipped")
    if rep.count("FAIL"):
        print("\n  Blocking failures:")
        for kind, name, detail in rep.results:
            if kind == "FAIL":
                print(f"    - {name}" + (f" ({detail})" if detail else ""))
    if rep.count("SKIP"):
        print("\n  Could not verify (hardware absent):")
        for kind, name, detail in rep.results:
            if kind == "SKIP":
                print(f"    - {name}")
    print("=" * 66)
    return 1 if rep.count("FAIL") else 0


if __name__ == "__main__":
    sys.exit(main())
