"""No-hardware behavior contracts for selected-camera calibration capture."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import calibration.capture_calibration as capture_module
from calibration.capture_calibration import (
    CalibrationCapture,
    LatestFrameCache,
    blur_score,
    detect_checkerboard,
    main as capture_main,
    parse_args,
    start_selected_camera,
)
from calibration.common import CalibrationSessionWriter


def checkerboard_rgb(square_size=40):
    """Return a crisp 12-by-9 square board with 11-by-8 inner corners."""
    squares = np.full((9, 12), 255, dtype=np.uint8)
    squares[::2, ::2] = 0
    squares[1::2, 1::2] = 0
    board = np.kron(squares, np.ones((square_size, square_size), dtype=np.uint8))
    return np.repeat(board[:, :, None], 3, axis=2)


def stationary_state(timestamp=100):
    return {
        "q_rad": [0.0] * 6,
        "qd_rad_s": [0.0] * 6,
        "tcp_pose": [0.0] * 6,
        "host_timestamp_ns": timestamp,
    }


def sample_paths(root):
    return sorted((root / "samples").glob("*.json"))


def test_latest_cache_keeps_a_private_latest_rgb_frame():
    """Aliased RGB or stale auxiliary camera data must not leak into a save."""
    cache = LatestFrameCache()
    rgb = checkerboard_rgb()
    cache.update({"rgb": rgb, "host_timestamp_ns": 100, "depth": "ignored"})
    rgb[:, :, :] = 17

    cached = cache.latest()
    assert cached["host_timestamp_ns"] == 100
    assert np.any(cached["rgb"] != 17)
    assert set(cached) == {"rgb", "host_timestamp_ns"}


def test_capture_saves_stationary_frame_and_joint_angles_once():
    """Terminal capture publishes one image plus flange-FK joint state."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        writer = CalibrationSessionWriter.create(root, mode="eye-in-hand", camera="d435i")
        capture = CalibrationCapture(writer, min_sharpness=20.0, max_joint_speed=0.02)

        capture.update_frame({"rgb": checkerboard_rgb(), "host_timestamp_ns": 100})
        assert capture.request_save() is None
        assert capture.consume_save_request(stationary_state()).startswith("saved: ")
        assert capture.consume_save_request(stationary_state()) == "no save requested"

        paths = sample_paths(root)
        assert len(paths) == 1
        saved = json.loads(paths[0].read_text(encoding="utf-8"))
        assert saved["q_rad"] == [0.0] * 6
        assert saved["qd_rad_s"] == [0.0] * 6
        assert "tcp_pose" not in saved
        assert saved["host_timestamp_ns"] == 100


def test_capture_rejects_moving_or_unsynchronised_inputs():
    """Motion and timestamp gates protect image/joint synchronization."""
    assert detect_checkerboard(checkerboard_rgb()).shape == (88, 2)

    cases = [
        (checkerboard_rgb(), {**stationary_state(), "qd_rad_s": [0.03] + [0.0] * 5}, "rejected: moving"),
        (checkerboard_rgb(), stationary_state(timestamp=500_000_101), "rejected: stale state"),
        (checkerboard_rgb(), stationary_state(timestamp=1_000_000_101), "rejected: stale state"),
        (checkerboard_rgb(), {**stationary_state(), "q_rad": [float("nan")] * 6}, "rejected: invalid state"),
    ]
    for rgb, state, expected in cases:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "session"
            writer = CalibrationSessionWriter.create(root, mode="eye-in-hand", camera="d435i")
            capture = CalibrationCapture(writer, min_sharpness=20.0, max_joint_speed=0.02)
            capture.update_frame({"rgb": rgb, "host_timestamp_ns": 100})
            capture.request_save()
            assert capture.consume_save_request(state) == expected
            assert sample_paths(root) == []


def test_capture_rejects_save_before_sampler_has_first_snapshot():
    """A quick S press must not throw and disable capture for the session."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        writer = CalibrationSessionWriter.create(
            root,
            mode="eye-in-hand",
            camera="d435i",
        )
        capture = CalibrationCapture(
            writer,
            min_sharpness=20.0,
            max_joint_speed=0.02,
        )
        capture.update_frame({
            "rgb": checkerboard_rgb(),
            "host_timestamp_ns": 100,
        })
        capture.request_save()

        assert capture.consume_save_request(None) == "rejected: invalid state"
        assert sample_paths(root) == []


def test_selected_camera_factory_constructs_only_the_requested_stream():
    """Selecting one camera must not touch the other hardware implementation."""
    cache = LatestFrameCache()
    constructed = []

    class D435iFake:
        def __init__(self, callback):
            constructed.append(("d435i", callback))

    class ExternalFake:
        def __init__(self, callback):
            constructed.append(("external", callback))

    stream = start_selected_camera(
        "d435i", cache.update,
        d435i_constructor=D435iFake,
        external_constructor=ExternalFake,
    )
    assert isinstance(stream, D435iFake)
    assert constructed == [("d435i", cache.update)]

    stream = start_selected_camera(
        "external", cache.update,
        d435i_constructor=D435iFake,
        external_constructor=ExternalFake,
    )
    assert isinstance(stream, ExternalFake)
    assert constructed[-1] == ("external", cache.update)

    try:
        start_selected_camera("unknown", cache.update,
                              d435i_constructor=D435iFake,
                              external_constructor=ExternalFake)
    except ValueError as exc:
        assert "unknown camera" in str(exc)
    else:
        raise AssertionError("unknown camera mode was accepted")


def test_capture_cli_parses_paths_and_rejects_incompatible_pair_before_teleop():
    """An invalid mode/camera pair must never reach hardware construction."""
    args = parse_args([
        "--mode", "eye-in-hand",
        "--camera", "external",
        "--output", "x",
    ])
    assert args.camera == "external"
    assert args.output == Path("x")
    assert getattr(args, "use_gripper", True) is False
    assert parse_args([
        "--mode", "eye-to-hand", "--camera", "external", "--output", "x",
        "--use-gripper",
    ]).use_gripper is True

    gello_teleop = _import_gello_teleop_without_hardware()
    original = gello_teleop.GelloTeleop
    constructed = []

    class NeverConstruct:
        def __init__(self, **kwargs):
            constructed.append(kwargs)

    gello_teleop.GelloTeleop = NeverConstruct
    try:
        error = io.StringIO()
        with redirect_stderr(error):
            status = capture_main([
                "--mode", "eye-in-hand",
                "--camera", "external",
                "--output", "x",
            ])
    finally:
        gello_teleop.GelloTeleop = original

    assert status == 2
    assert constructed == []
    assert "compatible camera" in error.getvalue()


def test_capture_constructs_teleop_without_gripper_by_default():
    """A board held before calibration must not be reopened by GELLO J6."""
    gello_teleop = _import_gello_teleop_without_hardware()
    original = gello_teleop.GelloTeleop
    constructed = []

    class StopAfterConstruction(RuntimeError):
        pass

    class FakeTeleop:
        def __init__(self, *, target, use_gripper):
            constructed.append((target, use_gripper))
            raise StopAfterConstruction()

    gello_teleop.GelloTeleop = FakeTeleop
    try:
        with redirect_stderr(io.StringIO()):
            status = capture_main([
                "--mode", "eye-to-hand", "--camera", "external", "--output", "x",
            ])
    finally:
        gello_teleop.GelloTeleop = original

    assert status == 1
    assert constructed == [("mirror", False)]


def test_capture_cli_script_entrypoint_can_show_help():
    """The documented python calibration/... command must import successfully."""
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "calibration" / "capture_calibration.py"),
            "--help",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--mode" in result.stdout
    assert "--camera" in result.stdout
    assert "--output" in result.stdout


def test_capture_cli_orchestrates_selected_camera_sampler_and_save():
    """Wrong target/order/source or missing cleanup/finalization must fail."""
    events = []
    sampler_instances = []
    gello_teleop = _import_gello_teleop_without_hardware()
    from data_collection import recorder as recorder_module

    class Backend:
        robot = object()
        gripper = object()

    class FakeTeleop:
        def __init__(self, *, target, use_gripper):
            events.append(("teleop", target, use_gripper))
            self.backend = Backend()

        def connect_backend(self):
            events.append("backend_connect")

        def connect_gello(self):
            events.append("gello_connect")

        def run(self, auxiliary_key_handler=None, auxiliary_tick_handler=None,
                auxiliary_shutdown_handler=None):
            events.append("run")
            auxiliary_key_handler(83)
            auxiliary_tick_handler({
                "phase": "teleop",
                "gello_angles": [9.0] * 7,
                "requested_q": [9.0] * 6,
                "gripper_ctrl": 255.0,
                "engaged": True,
            })
            auxiliary_shutdown_handler()

    class FakeStream:
        def __init__(self, on_frame):
            self.on_frame = on_frame

        def start(self):
            events.append("stream_start")
            self.on_frame({
                "rgb": checkerboard_rgb(),
                "host_timestamp_ns": 100,
            })
            return {"serial": "selected-camera"}

        def stop(self):
            events.append("stream_stop")

    class FakeSampler:
        def __init__(self, robot, gripper):
            assert robot is Backend.robot
            assert gripper is Backend.gripper
            events.append("sampler_construct")
            self.snapshots = 0
            sampler_instances.append(self)

        def start(self):
            events.append("sampler_start")

        def snapshot(self):
            self.snapshots += 1
            events.append("sampler_snapshot")
            return stationary_state(), {"ignored": True}

        def stop(self):
            events.append("sampler_stop")

    selected = []

    def fake_start_selected_camera(camera, on_frame):
        selected.append(camera)
        events.append(("camera", camera))
        return FakeStream(on_frame)

    original_teleop = gello_teleop.GelloTeleop
    original_sampler = recorder_module.HardwareStateSampler
    original_camera_factory = capture_module.start_selected_camera
    gello_teleop.GelloTeleop = FakeTeleop
    recorder_module.HardwareStateSampler = FakeSampler
    capture_module.start_selected_camera = fake_start_selected_camera
    try:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "capture"
            console = io.StringIO()
            with redirect_stdout(console):
                status = capture_main([
                    "--mode", "eye-in-hand",
                    "--camera", "d435i",
                    "--output", str(output),
                ])
            manifest = json.loads(
                (output / "session.json").read_text(encoding="utf-8")
            )
            sample = json.loads(sample_paths(output)[0].read_text(encoding="utf-8"))
    finally:
        gello_teleop.GelloTeleop = original_teleop
        recorder_module.HardwareStateSampler = original_sampler
        capture_module.start_selected_camera = original_camera_factory

    assert status == 0
    assert "[Calibration] saved" in console.getvalue()
    assert selected == ["d435i"]
    assert sampler_instances[0].snapshots == 1
    assert sample["q_rad"] == [0.0] * 6
    assert manifest["camera_metadata"] == {"serial": "selected-camera"}
    assert manifest["sample_count"] == 1
    assert isinstance(manifest["ended_at_ns"], int)
    assert events == [
        ("teleop", "mirror", False),
        "backend_connect",
        "gello_connect",
        ("camera", "d435i"),
        "stream_start",
        "sampler_construct",
        "sampler_start",
        "run",
        "sampler_snapshot",
        "stream_stop",
        "sampler_stop",
    ]


def test_capture_cli_finalizes_session_when_camera_cleanup_fails():
    """One cleanup failure must not skip later cleanup or session finalization."""
    events = []
    gello_teleop = _import_gello_teleop_without_hardware()
    from data_collection import recorder as recorder_module

    class FakeTeleop:
        backend = types.SimpleNamespace(robot=object(), gripper=object())

        def __init__(self, *, target, use_gripper):
            assert target == "mirror"
            assert use_gripper is False

        def connect_backend(self):
            pass

        def connect_gello(self):
            pass

        def run(self, auxiliary_key_handler=None, auxiliary_tick_handler=None,
                auxiliary_shutdown_handler=None):
            events.append("run")
            auxiliary_shutdown_handler()

    class FailingStopStream:
        def start(self):
            return {}

        def stop(self):
            events.append("stream_stop")
            raise RuntimeError("camera shutdown failed")

    class FakeSampler:
        def __init__(self, robot, gripper):
            pass

        def start(self):
            pass

        def stop(self):
            events.append("sampler_stop")

    original_teleop = gello_teleop.GelloTeleop
    original_sampler = recorder_module.HardwareStateSampler
    original_camera_factory = capture_module.start_selected_camera
    gello_teleop.GelloTeleop = FakeTeleop
    recorder_module.HardwareStateSampler = FakeSampler
    capture_module.start_selected_camera = (
        lambda camera, on_frame: FailingStopStream()
    )
    try:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "capture"
            error = io.StringIO()
            with redirect_stderr(error):
                status = capture_main([
                    "--mode", "eye-in-hand",
                    "--camera", "d435i",
                    "--output", str(output),
                ])
            manifest = json.loads(
                (output / "session.json").read_text(encoding="utf-8")
            )
    finally:
        gello_teleop.GelloTeleop = original_teleop
        recorder_module.HardwareStateSampler = original_sampler
        capture_module.start_selected_camera = original_camera_factory

    assert status == 1
    assert events == ["run", "stream_stop", "sampler_stop"]
    assert isinstance(manifest["ended_at_ns"], int)
    assert "Camera cleanup failed" in error.getvalue()


def test_capture_setup_failure_stops_producers_before_connections():
    """A partial sampler start must be stopped before its robot is disconnected."""
    events = []
    gello_teleop = _import_gello_teleop_without_hardware()
    from data_collection import recorder as recorder_module

    class Backend:
        robot = object()
        gripper = object()

        def close(self):
            events.append("backend_close")

    class Gello:
        def disconnect(self):
            events.append("gello_disconnect")

    class FakeTeleop:
        def __init__(self, *, target, use_gripper):
            assert target == "mirror"
            assert use_gripper is False
            self.backend = Backend()
            self.gello = Gello()
            self.gello_connected = False

        def connect_backend(self):
            events.append("backend_connect")

        def connect_gello(self):
            events.append("gello_connect")
            self.gello_connected = True

    class FakeStream:
        def start(self):
            events.append("stream_start")
            return {}

        def stop(self):
            events.append("stream_stop")

    class FailingStartSampler:
        def __init__(self, robot, gripper):
            pass

        def start(self):
            events.append("sampler_start")
            raise RuntimeError("sampler start failed")

        def stop(self):
            events.append("sampler_stop")

    original_teleop = gello_teleop.GelloTeleop
    original_sampler = recorder_module.HardwareStateSampler
    original_camera_factory = capture_module.start_selected_camera
    gello_teleop.GelloTeleop = FakeTeleop
    recorder_module.HardwareStateSampler = FailingStartSampler
    capture_module.start_selected_camera = (
        lambda camera, on_frame: FakeStream()
    )
    try:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "capture"
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                status = capture_main([
                    "--mode", "eye-in-hand",
                    "--camera", "d435i",
                    "--output", str(output),
                ])
            manifest = json.loads(
                (output / "session.json").read_text(encoding="utf-8")
            )
    finally:
        gello_teleop.GelloTeleop = original_teleop
        recorder_module.HardwareStateSampler = original_sampler
        capture_module.start_selected_camera = original_camera_factory

    assert status == 1
    assert events == [
        "backend_connect",
        "gello_connect",
        "stream_start",
        "sampler_start",
        "stream_stop",
        "sampler_stop",
        "backend_close",
        "gello_disconnect",
    ]
    assert isinstance(manifest["ended_at_ns"], int)


def test_capture_pre_loop_failure_stops_producers_before_connections():
    """Viewer startup failure must not leak or disconnect beneath producers."""
    events = []
    gello_teleop = _import_gello_teleop_without_hardware()
    from data_collection import recorder as recorder_module

    class Backend:
        name = "mirror"
        is_real = False
        robot = object()
        gripper = object()

        def connect(self):
            events.append("backend_connect")

        def close(self):
            events.append("backend_close")

        def status_line(self):
            return ""

    class Gello:
        def disconnect(self):
            events.append("gello_disconnect")

    teleop = gello_teleop.GelloTeleop.__new__(gello_teleop.GelloTeleop)
    teleop.backend = Backend()
    teleop.gello = Gello()
    teleop.gello_connected = False
    teleop.data = types.SimpleNamespace(qpos=np.zeros(6))
    teleop.joint_qpos_ids = list(range(6))
    teleop.model = object()
    teleop.headless = False
    teleop.prev_angles = None
    teleop.gripper_closed = False
    teleop.viewer = None
    teleop._print_banner = lambda *args: None

    def connect_gello():
        events.append("gello_connect")
        teleop.gello_connected = True

    teleop.connect_gello = connect_gello

    def construct_teleop(*, target, use_gripper):
        events.append(("teleop", target, use_gripper))
        return teleop

    def fail_viewer_launch(*args, **kwargs):
        events.append("viewer_launch")
        raise RuntimeError("viewer failed before loop")

    class FakeStream:
        def start(self):
            events.append("stream_start")
            return {}

        def stop(self):
            events.append("stream_stop")

    class FakeSampler:
        def __init__(self, robot, gripper):
            assert robot is Backend.robot
            assert gripper is Backend.gripper

        def start(self):
            events.append("sampler_start")

        def stop(self):
            events.append("sampler_stop")

    original_teleop = gello_teleop.GelloTeleop
    original_sampler = recorder_module.HardwareStateSampler
    original_camera_factory = capture_module.start_selected_camera
    original_viewer_launch = getattr(
        gello_teleop.mujoco.viewer,
        "launch_passive",
        None,
    )
    gello_teleop.GelloTeleop = construct_teleop
    recorder_module.HardwareStateSampler = FakeSampler
    capture_module.start_selected_camera = (
        lambda camera, on_frame: FakeStream()
    )
    gello_teleop.mujoco.viewer.launch_passive = fail_viewer_launch
    try:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "capture"
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                status = capture_main([
                    "--mode", "eye-in-hand",
                    "--camera", "d435i",
                    "--output", str(output),
                ])
            manifest = json.loads(
                (output / "session.json").read_text(encoding="utf-8")
            )
    finally:
        gello_teleop.GelloTeleop = original_teleop
        recorder_module.HardwareStateSampler = original_sampler
        capture_module.start_selected_camera = original_camera_factory
        if original_viewer_launch is None:
            delattr(gello_teleop.mujoco.viewer, "launch_passive")
        else:
            gello_teleop.mujoco.viewer.launch_passive = original_viewer_launch

    assert status == 1
    assert events == [
        ("teleop", "mirror", False),
        "backend_connect",
        "gello_connect",
        "stream_start",
        "sampler_start",
        "viewer_launch",
        "stream_stop",
        "sampler_stop",
        "backend_close",
        "gello_disconnect",
    ]
    assert isinstance(manifest["ended_at_ns"], int)


def test_shutdown_disengages_before_auxiliary_producers_and_connections():
    """Resource cleanup must not delay stop or outlive connection closure."""
    events = []
    gello_teleop = _import_gello_teleop_without_hardware()

    class Backend:
        def disengage(self):
            events.append("disengage")

        def status_line(self):
            events.append("status")
            return ""

        def close(self):
            events.append("backend_close")

    class Gello:
        def disconnect(self):
            events.append("gello_disconnect")

    teleop = gello_teleop.GelloTeleop.__new__(gello_teleop.GelloTeleop)
    teleop.backend = Backend()
    teleop.gello = Gello()
    teleop.gello_connected = True
    teleop.stop_recording = lambda: events.append("built_in_producers_stop")

    with redirect_stdout(io.StringIO()):
        teleop._shutdown(
            True,
            auxiliary_shutdown_handler=lambda: events.append(
                "auxiliary_producers_stop"
            ),
        )

    assert events == [
        "disengage",
        "built_in_producers_stop",
        "auxiliary_producers_stop",
        "status",
        "backend_close",
        "gello_disconnect",
    ]


def _import_gello_teleop_without_hardware():
    """Import the control loop with only the module surface this test needs."""
    mujoco = types.ModuleType("mujoco")
    viewer_module = types.ModuleType("mujoco.viewer")
    mujoco.viewer = viewer_module
    mujoco.mj_forward = lambda model, data: None
    sys.modules["mujoco"] = mujoco
    sys.modules["mujoco.viewer"] = viewer_module

    driver = types.ModuleType("gello_driver")
    driver.GelloArm = object
    driver.OPERATING_MODE = None
    sys.modules["gello_driver"] = driver

    from teleop import gello_teleop
    return gello_teleop


def _run_viewer_keys(keys, auxiliary_key_handler):
    gello_teleop = _import_gello_teleop_without_hardware()
    observed = {"engage": None}

    class Viewer:
        def sync(self):
            pass

    class ViewerContext:
        def __enter__(self):
            return Viewer()

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    def launch_passive(model, data, **kwargs):
        for keycode in keys:
            kwargs["key_callback"](keycode)
        return ViewerContext()

    gello_teleop.mujoco.viewer.launch_passive = launch_passive
    teleop = gello_teleop.GelloTeleop.__new__(gello_teleop.GelloTeleop)
    teleop.data = types.SimpleNamespace(qpos=np.zeros(6))
    teleop.joint_qpos_ids = list(range(6))
    teleop.model = object()
    teleop.headless = False
    teleop.backend = types.SimpleNamespace(
        attach_viewer=lambda viewer: None,
    )
    teleop.engage_params = lambda: (0.1, 1.0, False)
    teleop._print_banner = lambda *args: None
    teleop.attach_viewer = lambda viewer: None
    teleop._shutdown = lambda engaged, auxiliary_shutdown_handler=None: None

    def observe_loop(flags, threshold, ramp_time, auto_allowed,
                     auxiliary_tick_handler=None, shutdown_handler=None):
        observed["engage"] = flags["engage"]

    teleop._loop = observe_loop
    teleop.run(auxiliary_key_handler=auxiliary_key_handler)
    return observed


def test_auxiliary_key_hook_preserves_space_engagement():
    """Dropping unknown keys or stealing SPACE must break calibration controls."""
    seen = []
    observed = _run_viewer_keys([83, 32], seen.append)
    assert seen == [83]
    assert observed["engage"] is True


def test_failing_auxiliary_key_hook_is_disabled_without_stopping_native_keys():
    """A capture callback exception must not block SPACE or repeat each keypress."""
    seen = []

    def fail_once(keycode):
        seen.append(keycode)
        raise RuntimeError("capture failed")

    console = io.StringIO()
    with redirect_stdout(console):
        observed = _run_viewer_keys([83, 84, 32], fail_once)
    assert seen == [83]
    assert observed["engage"] is True
    assert "Auxiliary key handler disabled" in console.getvalue()


def _minimal_loop_teleop(iterations=2):
    gello_teleop = _import_gello_teleop_without_hardware()

    class Backend:
        is_real = False

        def __init__(self):
            self.running_checks = 0
            self.steps = 0

        def start_loop(self):
            pass

        def is_running(self):
            self.running_checks += 1
            return self.running_checks <= iterations

        def step(self, target, gripper_ctrl):
            self.steps += 1
            return True, "ok"

        def sync_view(self):
            pass

        def disengage(self):
            pass

        def status_line(self):
            return ""

        def close(self):
            pass

    teleop = gello_teleop.GelloTeleop.__new__(gello_teleop.GelloTeleop)
    teleop.backend = Backend()
    teleop.gello_connected = False
    teleop.gripper_closed = False
    teleop.prev_angles = None
    return teleop


def test_auxiliary_tick_hook_receives_fresh_control_state():
    """Missing fields or a reused mutable state dictionary must break capture."""
    teleop = _minimal_loop_teleop()
    states = []
    with redirect_stdout(io.StringIO()):
        teleop._loop(
            {"engage": False, "disengage": False, "gripper": False,
             "camera": False, "quit": False},
            threshold=0.1,
            ramp_time=1.0,
            auto_allowed=False,
            auxiliary_tick_handler=states.append,
        )

    assert len(states) == 2
    assert states[0] is not states[1]
    assert set(states[0]) == {
        "phase", "gello_angles", "requested_q", "gripper_ctrl", "engaged",
    }
    assert states[0] == {
        "phase": "teleop_input_missing",
        "gello_angles": None,
        "requested_q": None,
        "gripper_ctrl": 0.0,
        "engaged": True,
    }


def test_failing_auxiliary_tick_hook_is_disabled_without_stopping_control():
    """A capture-processing failure must not terminate the safety loop."""
    teleop = _minimal_loop_teleop(iterations=3)
    seen = []

    def fail_once(state):
        seen.append(state)
        raise RuntimeError("save failed")

    console = io.StringIO()
    with redirect_stdout(console):
        teleop._loop(
            {"engage": False, "disengage": False, "gripper": False,
             "camera": False, "quit": False},
            threshold=0.1,
            ramp_time=1.0,
            auto_allowed=False,
            auxiliary_tick_handler=fail_once,
        )

    assert len(seen) == 1
    assert teleop.backend.steps == 3
    assert "Auxiliary tick handler disabled" in console.getvalue()


def main():
    test_latest_cache_keeps_a_private_latest_rgb_frame()
    test_capture_saves_stationary_frame_and_joint_angles_once()
    test_capture_rejects_moving_or_unsynchronised_inputs()
    test_capture_rejects_save_before_sampler_has_first_snapshot()
    test_selected_camera_factory_constructs_only_the_requested_stream()
    test_capture_cli_parses_paths_and_rejects_incompatible_pair_before_teleop()
    test_capture_cli_script_entrypoint_can_show_help()
    test_capture_cli_orchestrates_selected_camera_sampler_and_save()
    test_capture_cli_finalizes_session_when_camera_cleanup_fails()
    test_capture_setup_failure_stops_producers_before_connections()
    test_capture_pre_loop_failure_stops_producers_before_connections()
    test_shutdown_disengages_before_auxiliary_producers_and_connections()
    test_auxiliary_key_hook_preserves_space_engagement()
    test_failing_auxiliary_key_hook_is_disabled_without_stopping_native_keys()
    test_auxiliary_tick_hook_receives_fresh_control_state()
    test_failing_auxiliary_tick_hook_is_disabled_without_stopping_control()
    print("PASS calibration capture contracts")


if __name__ == "__main__":
    main()
