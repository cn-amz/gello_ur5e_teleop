"""Fail-closed command line runner for fixed-task SmolVLA autonomy.

The parent process owns capture and RTDE.  CUDA/ONNX lives only in the spawned
worker created by :mod:`inference_worker`; no code in this module calls
``servoJ`` directly.
"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import signal
import threading
import time
import os
from typing import Callable, Sequence

import numpy as np

from data_collection.external_camera import DEFAULT_EXTERNAL_CAMERA

from .autonomy_types import CameraFrame
from .controller import AutonomyController, RunMode
from .inference_worker import start_inference_worker
from .latest import LatestCameraPair
from .runtime_package import RuntimePackageRecorder


CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
CAMERA_MAX_AGE_NS = 100_000_000
CAMERA_MAX_SKEW_NS = 50_000_000
DEFAULT_RUNTIME_PACKAGE_ROOT = Path(
    "/media/kaly-guo/gello_data/smolvla_diagnostics"
)
# Reusing one latent across a worker makes successive action chunks comparable.
# Fresh sampling every inference was measured to add block-to-block movement.
DEFAULT_FIXED_DIFFUSION_NOISE_SEED = 0
DEFAULT_CONTROL_HZ = 50.0

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SCENE_XML = _PROJECT_ROOT / "scenes" / "scene_ur5e_gripper.xml"
_UR5E_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


class RobotStateReader:
    """Return measured joints plus the last policy gripper closedness.

    RTDE provides the six joint measurements.  The AG-100 feedback is on a
    slower Modbus bus and must not be queried from this 50 Hz control thread,
    so the seventh policy-state component tracks the last accepted policy
    command (0=open, 1=closed).  It starts open, as required by the fixed
    banana-to-paper setup.
    """

    def __init__(self, backend, initial_gripper_closedness=0.0):
        self.backend = backend
        self._lock = threading.Lock()
        self._gripper_closedness = float(
            np.clip(initial_gripper_closedness, 0.0, 1.0)
        )

    def __call__(self):
        joints = np.asarray(self.backend.get_current_joints(), dtype=np.float32)
        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            raise ValueError("RTDE must return six finite joint positions")
        with self._lock:
            gripper = self._gripper_closedness
        return np.concatenate((joints, np.asarray([gripper], dtype=np.float32)))

    def set_gripper_closedness(self, value):
        with self._lock:
            self._gripper_closedness = float(np.clip(value, 0.0, 1.0))


@dataclass
class AutonomySession:
    """Resources whose lifetimes surround the controller state machine."""

    controller: AutonomyController
    wrist_stream: object
    external_stream: object

    def close(self):
        """Stop capture after controller shutdown; cleanup errors stay visible."""
        failures = []
        for stream in (self.external_stream, self.wrist_stream):
            if stream is None:
                continue
            try:
                stream.stop()
            except Exception as exc:  # camera cleanup must not skip the other stream
                failures.append(f"{type(exc).__name__}: {exc}")
        if failures:
            print("[Autonomy] camera cleanup failed: " + "; ".join(failures))


def build_parser():
    from teleop.real import config as real_config

    parser = argparse.ArgumentParser(
        description=(
            "Run fixed banana-to-white-paper SmolVLA autonomy. Default is "
            "dry-run: cameras and RTDE receive only, with no arm or gripper command."
        )
    )
    parser.add_argument("--models", type=Path, default=None,
                        help="directory containing deploy_config.json and ONNX weights; overrides YAML")
    parser.add_argument("--config", type=Path, default=None,
                        help="optional YAML run config (inference_hz/execution_points)")
    parser.add_argument(
        "--backend", choices=("real", "sim"), default="real",
        help=("real: existing RTDE/camera flow (default); sim: MuJoCo dual-RGB "
              "integration run with no hardware access"),
    )
    parser.add_argument("--execute", action="store_true",
                        help="allow physical motion after all startup gates pass")
    parser.add_argument("--confirm-fixed-task", action="store_true",
                        help="confirm the fixed banana-to-white-paper scene is ready")
    parser.add_argument("--robot-ip", default=real_config.UR5E_IP,
                        help="UR5e RTDE address")
    parser.add_argument("--external-camera", default=DEFAULT_EXTERNAL_CAMERA,
                        help="stable V4L2 path for cam2 (the fixed external RGB camera)")
    parser.add_argument("--log-dir", type=Path, default=Path("autonomy_runs"),
                        help="directory where per-run JSONL audit logs are written")
    noise_group = parser.add_mutually_exclusive_group()
    noise_group.add_argument(
        "--fixed-diffusion-noise-seed",
        type=int,
        default=DEFAULT_FIXED_DIFFUSION_NOISE_SEED,
        help="reuse one diffusion-noise sample for this worker (default: 0)",
    )
    noise_group.add_argument(
        "--fresh-diffusion-noise",
        action="store_const",
        const=None,
        dest="fixed_diffusion_noise_seed",
        help="draw a new diffusion-noise sample for every inference (diagnostic)",
    )
    parser.add_argument("--diagnostic-servo-hold", action="store_true")
    parser.add_argument("--record-runtime-package", action="store_true")
    parser.add_argument(
        "--sim-seed", type=int, default=0,
        help="MuJoCo reset seed used with --backend sim (default: 0)",
    )
    parser.add_argument(
        "--sim-domain-randomization", action="store_true",
        help="enable the existing PickPlaceEnv randomization with --backend sim",
    )
    parser.add_argument(
        "--runtime-package-root",
        type=Path,
        default=DEFAULT_RUNTIME_PACKAGE_ROOT,
    )
    return parser


def load_run_config(path: Path | None) -> dict:
    """Load optional user timing configuration without changing safe defaults."""
    if path is None:
        return {"models": None, "control_hz": DEFAULT_CONTROL_HZ,
                "inference_hz": DEFAULT_CONTROL_HZ, "execution_points": 1,
                "environment": {}, "runtime_provider": "cuda",
                "trt_fp16": False, "trt_engine_cache_dir": None}
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("YAML config requires PyYAML; install pyyaml") from exc
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError("run config must contain a YAML mapping")
    timing = raw.get("timing", raw)
    if not isinstance(timing, dict):
        raise ValueError("run config timing must be a YAML mapping")
    environment = raw.get("environment", {})
    if not isinstance(environment, dict):
        raise ValueError("run config environment must be a YAML mapping")
    environment = {
        str(key): os.path.expandvars(str(value))
        for key, value in environment.items()
    }
    inference = raw.get("inference", {})
    if not isinstance(inference, dict):
        raise ValueError("run config inference must be a YAML mapping")
    runtime_provider = str(inference.get("provider", "cuda")).lower()
    if runtime_provider == "tensorrt":
        runtime_provider = "trt"
    if runtime_provider not in {"cuda", "trt"}:
        raise ValueError("inference.provider must be 'cuda' or 'trt'")
    trt_fp16 = inference.get("trt_fp16", False)
    if not isinstance(trt_fp16, bool):
        raise ValueError("inference.trt_fp16 must be a boolean")
    trt_engine_cache_dir = inference.get("trt_engine_cache_dir")
    if trt_engine_cache_dir is not None:
        trt_engine_cache_dir = os.path.expandvars(str(trt_engine_cache_dir))
    control_hz = float(timing.get("control_hz", DEFAULT_CONTROL_HZ))
    inference_hz = timing.get("inference_hz")
    execution_points = timing.get("execution_points")
    if control_hz <= 0:
        raise ValueError("control_hz must be positive")
    if execution_points is None and inference_hz is None:
        execution_points = 1
        inference_hz = control_hz
    elif execution_points is None:
        inference_hz = float(inference_hz)
        if inference_hz <= 0 or inference_hz > control_hz:
            raise ValueError("inference_hz must be in (0, control_hz]")
        execution_points = max(1, int(round(control_hz / inference_hz)))
    else:
        execution_points = int(execution_points)
        if execution_points < 1:
            raise ValueError("execution_points must be >= 1")
        derived_hz = control_hz / execution_points
        if inference_hz is None:
            inference_hz = derived_hz
        elif abs(float(inference_hz) - derived_hz) > 0.05:
            raise ValueError(
                "inference_hz and execution_points disagree; "
                f"expected about {derived_hz:.3f} Hz"
            )
    return {
        "models": raw.get("models"),
        "environment": environment,
        "control_hz": control_hz,
        "inference_hz": float(inference_hz),
        "execution_points": execution_points,
        "runtime_provider": runtime_provider,
        "trt_fp16": trt_fp16,
        "trt_engine_cache_dir": trt_engine_cache_dir,
    }


def build_tcp_height_checker():
    """Load the same mounted MuJoCo geometry used by GELLO teleoperation."""
    import mujoco

    from teleop.real.fk import MujocoTcpHeightChecker
    from teleop.sim_mounts import mount_ag95_at_flange, mount_d435i_aligned_to_park

    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    mount_ag95_at_flange(model)
    mount_d435i_aligned_to_park(model)
    joint_qpos_ids = [model.joint(name).qposadr[0] for name in _UR5E_JOINT_NAMES]
    return MujocoTcpHeightChecker(model, joint_qpos_ids)


def _frame_callback(update_frame):
    """Make a minimal capture callback; policy and RTDE never run here."""
    def callback(payload):
        rgb = np.ascontiguousarray(np.asarray(payload["rgb"], dtype=np.uint8))
        update_frame(CameraFrame(rgb=rgb, captured_ns=time.monotonic_ns()))

    return callback


def _verify_camera_metadata(wrist_metadata, external_metadata):
    color = wrist_metadata.get("color", {})
    wrist_size = (color.get("width"), color.get("height"))
    actual = external_metadata.get("actual", {})
    external_size = (actual.get("width"), actual.get("height"))
    expected = (CAMERA_WIDTH, CAMERA_HEIGHT)
    if wrist_size != expected:
        raise RuntimeError(f"cam1 wrist D435i is {wrist_size}, expected {expected}")
    if external_size != expected:
        raise RuntimeError(f"cam2 external RGB is {external_size}, expected {expected}")
    if external_metadata.get("color_order") != "RGB":
        raise RuntimeError("cam2 external RGB stream did not report RGB color order")


def build_controller(
    *,
    models_dir: Path,
    robot_ip: str,
    external_camera: str,
    mode: RunMode,
    use_gripper: bool,
    log_dir: Path,
    stop_requested: Callable[[], bool],
    fixed_diffusion_noise_seed: int | None = None,
    diagnostic_servo_hold: bool = False,
    record_runtime_package: bool = False,
    runtime_package_root: Path = DEFAULT_RUNTIME_PACKAGE_ROOT,
    inference_period_points: int = 1,
    runtime_environment: dict[str, str] | None = None,
    runtime_provider: str = "cuda",
    trt_engine_cache_dir: Path | None = None,
    trt_fp16: bool = False,
):
    """Construct camera, RTDE-safety, and CUDA-worker dependencies safely."""
    runtime_package = None
    runtime_package_path = None
    backend = None
    worker = None
    wrist_stream = None
    external_stream = None
    try:
        if record_runtime_package:
            runtime_package = RuntimePackageRecorder(
                runtime_package_root,
                manifest={
                    "schema_version": 1,
                    "mode": mode.value,
                    "diagnostic_servo_hold": bool(diagnostic_servo_hold),
                    "fixed_diffusion_noise_seed": fixed_diffusion_noise_seed,
                    "models_dir_name": models_dir.name,
                    "control_dt_ns": 20_000_000,
                    "jpeg_quality": 80,
                },
            )
            runtime_package_path = runtime_package.start()

        from data_collection import D435iStream, ExternalCameraStream
        from teleop.real.backends import RealBackend

        frames = LatestCameraPair(
            max_age_ns=CAMERA_MAX_AGE_NS,
            max_skew_ns=CAMERA_MAX_SKEW_NS,
            frame_shape=(CAMERA_HEIGHT, CAMERA_WIDTH, 3),
        )
        backend = RealBackend(
            ip=robot_ip,
            dry_run=(mode is RunMode.DRY_RUN),
            use_gripper=use_gripper,
            fk_check=build_tcp_height_checker(),
        )
        state_reader = RobotStateReader(backend)
        worker = start_inference_worker(
            models_dir,
            fixed_diffusion_noise_seed=fixed_diffusion_noise_seed,
            runtime_package_path=runtime_package_path,
            runtime_environment=runtime_environment,
            runtime_provider=runtime_provider,
            trt_engine_cache_dir=trt_engine_cache_dir,
            trt_fp16=trt_fp16,
        )
        # cam1 is the wrist D435i; cam2 is the fixed external RGB camera.
        wrist_stream = D435iStream(
            _frame_callback(frames.update_cam1),
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            fps=CAMERA_FPS,
            enable_imu=False,
        )
        wrist_metadata = wrist_stream.start()
        external_stream = ExternalCameraStream(
            _frame_callback(frames.update_cam2),
            device=external_camera,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            fps=CAMERA_FPS,
        )
        external_metadata = external_stream.start()
        _verify_camera_metadata(wrist_metadata, external_metadata)
        controller = AutonomyController(
            backend=backend,
            frames=frames,
            worker=worker,
            state_reader=state_reader,
            mode=mode,
            audit_root=log_dir,
            stop_requested=stop_requested,
            diagnostic_servo_hold=diagnostic_servo_hold,
            runtime_package=runtime_package,
            inference_period_points=inference_period_points,
        )
        return AutonomySession(controller, wrist_stream, external_stream)
    except BaseException:
        for resource, method_name in (
            (external_stream, "stop"),
            (wrist_stream, "stop"),
            (worker, "close"),
            (backend, "close"),
        ):
            if resource is None:
                continue
            try:
                getattr(resource, method_name)()
            except BaseException:
                pass
        if runtime_package is not None:
            try:
                runtime_package.close("startup_failed")
            except BaseException:
                pass
        raise


def build_simulation_controller(
    *,
    models_dir: Path,
    log_dir: Path,
    stop_requested: Callable[[], bool],
    fixed_diffusion_noise_seed: int | None = None,
    record_runtime_package: bool = False,
    runtime_package_root: Path = DEFAULT_RUNTIME_PACKAGE_ROOT,
    inference_period_points: int = 1,
    runtime_environment: dict[str, str] | None = None,
    runtime_provider: str = "cuda",
    trt_engine_cache_dir: Path | None = None,
    trt_fp16: bool = False,
    seed: int | None = 0,
    domain_randomization: bool = False,
):
    """Build the offline MuJoCo variant without importing RTDE or cameras."""
    runtime_package = None
    worker = None
    backend = None
    try:
        if record_runtime_package:
            runtime_package = RuntimePackageRecorder(
                runtime_package_root,
                manifest={
                    "schema_version": 1,
                    "mode": RunMode.SIMULATION.value,
                    "fixed_diffusion_noise_seed": fixed_diffusion_noise_seed,
                    "models_dir_name": models_dir.name,
                    "control_dt_ns": 20_000_000,
                    "jpeg_quality": 80,
                    "simulation": {
                        "seed": seed,
                        "domain_randomization": bool(domain_randomization),
                    },
                },
            )
            runtime_package.start()
        from .simulation import build_simulation

        backend, frames = build_simulation(
            seed=seed, domain_randomization=domain_randomization
        )
        worker = start_inference_worker(
            models_dir,
            fixed_diffusion_noise_seed=fixed_diffusion_noise_seed,
            runtime_package_path=(None if runtime_package is None else runtime_package.path),
            runtime_environment=runtime_environment,
            runtime_provider=runtime_provider,
            trt_engine_cache_dir=trt_engine_cache_dir,
            trt_fp16=trt_fp16,
        )
        controller = AutonomyController(
            backend=backend,
            frames=frames,
            worker=worker,
            state_reader=lambda: np.asarray(
                backend.environment.get_smolvla_state(), dtype=np.float32
            ),
            mode=RunMode.SIMULATION,
            audit_root=log_dir,
            stop_requested=stop_requested,
            runtime_package=runtime_package,
            inference_period_points=inference_period_points,
        )
        return AutonomySession(controller, None, None)
    except BaseException:
        for resource, method_name in ((worker, "close"), (backend, "close")):
            if resource is not None:
                try:
                    getattr(resource, method_name)()
                except BaseException:
                    pass
        if runtime_package is not None:
            try:
                runtime_package.close("startup_failed")
            except BaseException:
                pass
        raise


@contextmanager
def _operator_stop_event():
    """Translate Ctrl+C/SIGTERM into an audited controller stop condition."""
    event = threading.Event()
    previous = {}

    def request_stop(signum, _frame):
        print(f"\n[Autonomy] stop requested by signal {signum}")
        event.set()

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, request_stop)
        yield event
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def main(argv: Sequence[str] | None = None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.execute and not args.confirm_fixed_task:
        parser.error("--execute requires --confirm-fixed-task")
    if args.backend == "sim" and args.execute:
        parser.error("--backend sim executes MuJoCo; do not pass --execute")
    if args.backend == "sim" and args.diagnostic_servo_hold:
        parser.error("--diagnostic-servo-hold is only available with --backend real")
    try:
        timing = load_run_config(args.config)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    models_dir = args.models
    if models_dir is None and timing.get("models"):
        models_dir = Path(timing["models"]).expanduser()
        if not models_dir.is_absolute() and args.config is not None:
            models_dir = (args.config.parent / models_dir).resolve()
    if models_dir is None:
        parser.error("--models is required unless the YAML contains models: <onnx directory>")
    trt_engine_cache_dir = timing.get("trt_engine_cache_dir")
    if trt_engine_cache_dir is not None:
        trt_engine_cache_dir = Path(trt_engine_cache_dir).expanduser()
        if not trt_engine_cache_dir.is_absolute() and args.config is not None:
            trt_engine_cache_dir = (args.config.parent / trt_engine_cache_dir).resolve()
    mode = (
        RunMode.SIMULATION if args.backend == "sim"
        else (RunMode.EXECUTING if args.execute else RunMode.DRY_RUN)
    )
    session = None
    try:
        with _operator_stop_event() as operator_stop:
            if mode is RunMode.SIMULATION:
                session = build_simulation_controller(
                    models_dir=models_dir,
                    log_dir=args.log_dir,
                    stop_requested=operator_stop.is_set,
                    fixed_diffusion_noise_seed=args.fixed_diffusion_noise_seed,
                    record_runtime_package=args.record_runtime_package,
                    runtime_package_root=args.runtime_package_root,
                    inference_period_points=timing["execution_points"],
                    runtime_environment=timing.get("environment", {}),
                    runtime_provider=timing["runtime_provider"],
                    trt_engine_cache_dir=trt_engine_cache_dir,
                    trt_fp16=timing["trt_fp16"],
                    seed=args.sim_seed,
                    domain_randomization=args.sim_domain_randomization,
                )
            else:
                session = build_controller(
                    models_dir=models_dir,
                    robot_ip=args.robot_ip,
                    external_camera=args.external_camera,
                    mode=mode,
                    use_gripper=(
                        mode is RunMode.EXECUTING and not args.diagnostic_servo_hold
                    ),
                    log_dir=args.log_dir,
                    stop_requested=operator_stop.is_set,
                    fixed_diffusion_noise_seed=args.fixed_diffusion_noise_seed,
                    diagnostic_servo_hold=args.diagnostic_servo_hold,
                    record_runtime_package=args.record_runtime_package,
                    runtime_package_root=args.runtime_package_root,
                    inference_period_points=timing["execution_points"],
                    runtime_environment=timing.get("environment", {}),
                    runtime_provider=timing["runtime_provider"],
                    trt_engine_cache_dir=trt_engine_cache_dir,
                    trt_fp16=timing["trt_fp16"],
                )
            runtime_package = getattr(session.controller, "runtime_package", None)
            if args.record_runtime_package and runtime_package is not None:
                print(f"[Autonomy] runtime package: {runtime_package.path}")
            print(
                f"[Autonomy] mode={mode.value}; cam1=wrist D435i, "
                f"cam2=fixed external RGB; inference={timing['inference_hz']:.3f}Hz "
                f"execution_points={timing['execution_points']}; "
                f"provider={timing['runtime_provider']}; Ctrl+C stops immediately."
            )
            reason = session.controller.run()
    except KeyboardInterrupt:
        print("[Autonomy] interrupted before controller startup")
        return 130
    except Exception as exc:
        print(f"[Autonomy] startup failed: {type(exc).__name__}: {exc}")
        return 1
    finally:
        if session is not None:
            session.close()
    print(f"[Autonomy] stopped: {reason}")
    return 0 if reason in {"operator_stop", "runtime_timeout"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
