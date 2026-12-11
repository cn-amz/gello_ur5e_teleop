"""No-hardware contracts for the SmolVLA autonomy command."""

from contextlib import redirect_stderr
import io
from pathlib import Path
import sys

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from smolvla_edge_deploy.edge import autonomy
from smolvla_edge_deploy.edge.controller import RunMode


class FakeController:
    def __init__(self, reason="operator_stop"):
        self.reason = reason
        self.ran = False

    def run(self):
        self.ran = True
        return self.reason


class FakeSession:
    def __init__(self):
        self.controller = FakeController()
        self.closed = False

    def close(self):
        self.closed = True


def test_cli_defaults_to_dry_run_and_disables_gripper(tmp_path):
    observed = {}
    session = FakeSession()

    def fake_builder(**kwargs):
        observed.update(kwargs)
        return session

    original = autonomy.build_controller
    autonomy.build_controller = fake_builder
    try:
        assert autonomy.main(["--models", "models", "--log-dir", str(tmp_path)]) == 0
    finally:
        autonomy.build_controller = original
    assert observed["models_dir"] == Path("models")
    assert observed["mode"] is RunMode.DRY_RUN
    assert observed["use_gripper"] is False
    assert observed["fixed_diffusion_noise_seed"] == (
        autonomy.DEFAULT_FIXED_DIFFUSION_NOISE_SEED
    )
    assert observed["record_runtime_package"] is False
    assert observed["runtime_package_root"] == autonomy.DEFAULT_RUNTIME_PACKAGE_ROOT
    assert session.controller.ran is True
    assert session.closed is True


def test_execute_requires_fixed_task_confirmation():
    with redirect_stderr(io.StringIO()):
        try:
            autonomy.main(["--models", "models", "--execute"])
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError("--execute was accepted without confirmation")


def test_execute_enables_gripper_only_after_confirmation(tmp_path):
    observed = {}
    session = FakeSession()

    def fake_builder(**kwargs):
        observed.update(kwargs)
        return session

    original = autonomy.build_controller
    autonomy.build_controller = fake_builder
    try:
        assert autonomy.main([
            "--models", "models", "--log-dir", str(tmp_path), "--execute",
            "--confirm-fixed-task",
        ]) == 0
    finally:
        autonomy.build_controller = original
    assert observed["mode"] is RunMode.EXECUTING
    assert observed["use_gripper"] is True


def test_cli_forwards_fixed_noise_and_servo_hold_without_enabling_gripper(tmp_path):
    observed, session = {}, FakeSession()
    original = autonomy.build_controller
    autonomy.build_controller = lambda **kwargs: (observed.update(kwargs) or session)
    try:
        assert autonomy.main([
            "--models", "models", "--log-dir", str(tmp_path), "--execute",
            "--confirm-fixed-task", "--fixed-diffusion-noise-seed", "17",
            "--diagnostic-servo-hold",
        ]) == 0
    finally:
        autonomy.build_controller = original
    assert observed["fixed_diffusion_noise_seed"] == 17
    assert observed["diagnostic_servo_hold"] is True
    assert observed["use_gripper"] is False


def test_cli_can_restore_fresh_diffusion_noise_for_diagnosis(tmp_path):
    observed, session = {}, FakeSession()
    original = autonomy.build_controller
    autonomy.build_controller = lambda **kwargs: (observed.update(kwargs) or session)
    try:
        assert autonomy.main([
            "--models", "models", "--log-dir", str(tmp_path),
            "--fresh-diffusion-noise",
        ]) == 0
    finally:
        autonomy.build_controller = original
    assert observed["fixed_diffusion_noise_seed"] is None


def test_cli_forwards_runtime_package_options(tmp_path):
    observed, session = {}, FakeSession()
    original = autonomy.build_controller
    autonomy.build_controller = lambda **kwargs: (observed.update(kwargs) or session)
    try:
        assert autonomy.main([
            "--models", "models", "--record-runtime-package",
            "--runtime-package-root", str(tmp_path / "packages"),
        ]) == 0
    finally:
        autonomy.build_controller = original
    assert observed["record_runtime_package"] is True
    assert observed["runtime_package_root"] == tmp_path / "packages"


def test_cli_forwards_trt_config_to_existing_worker_path(tmp_path):
    observed, session = {}, FakeSession()
    config = tmp_path / "trt.yaml"
    config.write_text(
        "models: /models/fixed_task/onnx\n"
        "inference:\n"
        "  provider: trt\n"
        "  trt_fp16: true\n"
        "  trt_engine_cache_dir: /models/fixed_task/onnx/engines/ort_trt_fp16\n"
    )
    original = autonomy.build_controller
    autonomy.build_controller = lambda **kwargs: (observed.update(kwargs) or session)
    try:
        assert autonomy.main(["--config", str(config), "--log-dir", str(tmp_path)]) == 0
    finally:
        autonomy.build_controller = original
    assert observed["runtime_provider"] == "trt"
    assert observed["trt_fp16"] is True
    assert observed["trt_engine_cache_dir"] == Path(
        "/models/fixed_task/onnx/engines/ort_trt_fp16"
    )


def test_simulation_cli_uses_the_offline_builder_without_execute(tmp_path):
    observed, session = {}, FakeSession()
    original = autonomy.build_simulation_controller
    autonomy.build_simulation_controller = (
        lambda **kwargs: (observed.update(kwargs) or session)
    )
    try:
        assert autonomy.main([
            "--models", "models", "--backend", "sim", "--sim-seed", "9",
            "--sim-domain-randomization", "--log-dir", str(tmp_path),
        ]) == 0
    finally:
        autonomy.build_simulation_controller = original
    assert observed["models_dir"] == Path("models")
    assert observed["seed"] == 9
    assert observed["domain_randomization"] is True


def test_simulation_cli_forwards_trt_config_to_the_shared_worker(tmp_path):
    observed, session = {}, FakeSession()
    config = tmp_path / "sim-trt.yaml"
    config.write_text(
        "models: /models/fixed_task/onnx\n"
        "inference:\n"
        "  provider: trt\n"
        "  trt_fp16: false\n"
        "  trt_engine_cache_dir: /models/fixed_task/onnx/engines/ort_trt_fp32\n"
    )
    original = autonomy.build_simulation_controller
    autonomy.build_simulation_controller = (
        lambda **kwargs: (observed.update(kwargs) or session)
    )
    try:
        assert autonomy.main([
            "--config", str(config), "--backend", "sim", "--log-dir", str(tmp_path),
        ]) == 0
    finally:
        autonomy.build_simulation_controller = original
    assert observed["runtime_provider"] == "trt"
    assert observed["trt_fp16"] is False
    assert observed["trt_engine_cache_dir"] == Path(
        "/models/fixed_task/onnx/engines/ort_trt_fp32"
    )


def test_runtime_package_root_failure_happens_before_worker_start(tmp_path):
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    original = autonomy.start_inference_worker
    autonomy.start_inference_worker = (
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("worker started"))
    )
    try:
        try:
            autonomy.build_controller(
                models_dir=Path("models"), robot_ip="127.0.0.1",
                external_camera="/dev/null", mode=RunMode.DRY_RUN,
                use_gripper=False, log_dir=tmp_path / "audit",
                stop_requested=lambda: False, record_runtime_package=True,
                runtime_package_root=blocked,
            )
        except FileExistsError:
            pass
        else:
            raise AssertionError("blocked package root must fail")
    finally:
        autonomy.start_inference_worker = original


def test_robot_state_reader_tracks_last_commanded_gripper():
    class Backend:
        def get_current_joints(self):
            return np.arange(6, dtype=np.float64)

    reader = autonomy.RobotStateReader(Backend())
    assert np.array_equal(reader(), np.array([0, 1, 2, 3, 4, 5, 0], np.float32))
    reader.set_gripper_closedness(0.75)
    assert reader()[-1] == np.float32(0.75)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(prefix="smolvla-autonomy-cli-") as root:
        path = Path(root)
        test_cli_defaults_to_dry_run_and_disables_gripper(path)
        test_execute_requires_fixed_task_confirmation()
        test_execute_enables_gripper_only_after_confirmation(path)
        test_cli_forwards_fixed_noise_and_servo_hold_without_enabling_gripper(path)
        test_cli_can_restore_fresh_diffusion_noise_for_diagnosis(path)
        test_cli_forwards_runtime_package_options(path)
        test_simulation_cli_uses_the_offline_builder_without_execute(path)
        test_runtime_package_root_failure_happens_before_worker_start(path)
    test_robot_state_reader_tracks_last_commanded_gripper()
    print("PASS autonomous CLI")
