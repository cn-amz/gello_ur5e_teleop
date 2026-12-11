"""Offline contracts for the CUDA child-process environment."""

from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from smolvla_edge_deploy.edge.environment import (
    cuda_child_environment,
    cuda_library_dirs,
    tensorrt_library_dir,
)
from smolvla_edge_deploy.edge.runtime import SmolVLARuntime
from smolvla_edge_deploy.edge import runtime as runtime_module


def test_cuda_library_dirs_use_conda_site_packages():
    root = Path("/opt/conda/envs/smolvla")
    cublas, cudnn = cuda_library_dirs(root, (3, 12))
    assert cublas == root / "lib/python3.12/site-packages/nvidia/cu13/lib"
    assert cudnn == root / "lib/python3.12/site-packages/nvidia/cudnn/lib"


def test_tensorrt_library_dir_uses_active_conda_site_packages():
    root = Path("/opt/conda/envs/smolvla")
    assert tensorrt_library_dir(root, (3, 12)) == (
        root / "lib/python3.12/site-packages/tensorrt_libs"
    )


def test_child_environment_prepends_without_mutating_parent():
    base = {"LD_LIBRARY_PATH": "/existing", "KEEP": "yes"}
    result = cuda_child_environment(base, Path("/opt/conda/envs/smolvla"))
    assert result["KEEP"] == "yes"
    assert result["LD_LIBRARY_PATH"].endswith(":/existing")
    assert base["LD_LIBRARY_PATH"] == "/existing"


def test_child_environment_falls_back_to_the_running_interpreter_prefix():
    actual = cuda_child_environment({})
    cublas_dir, cudnn_dir = cuda_library_dirs(Path(sys.prefix), sys.version_info[:2])
    assert actual["LD_LIBRARY_PATH"].split(":")[:2] == [
        str(cublas_dir), str(cudnn_dir)
    ]
    assert actual["LD_LIBRARY_PATH"].split(":")[2] == str(
        tensorrt_library_dir(Path(sys.prefix), sys.version_info[:2])
    )


def test_require_provider_rejects_cpu_fallback_for_either_graph():
    class FakeSession:
        def __init__(self, providers):
            self.providers = providers

        def get_providers(self):
            return self.providers

    runtime = SmolVLARuntime.__new__(SmolVLARuntime)
    runtime.sess_g1 = FakeSession(["CPUExecutionProvider"])
    runtime.sess_g2 = FakeSession(["CUDAExecutionProvider"])
    try:
        runtime.require_provider("CUDAExecutionProvider")
    except RuntimeError as exc:
        assert "CPUExecutionProvider" in str(exc)
    else:
        raise AssertionError("CPU fallback must be rejected")
    runtime.sess_g1 = FakeSession(["CUDAExecutionProvider"])
    runtime.sess_g2 = FakeSession(["CPUExecutionProvider"])
    try:
        runtime.require_provider("CUDAExecutionProvider")
    except RuntimeError as exc:
        assert "G2" in str(exc)
    else:
        raise AssertionError("G2 CPU fallback must be rejected")


def test_runtime_cuda_cli_requires_provider_and_returns_nonzero_on_bad_self_test():
    observed = {}

    class FakeRuntime:
        def __init__(self, models, provider, engines_dir, trt_fp16):
            observed["models"] = models
            observed["provider"] = provider
            observed["trt_fp16"] = trt_fp16

        def require_provider(self, provider):
            observed["required_provider"] = provider

        def self_test(self):
            return False

    original = runtime_module.SmolVLARuntime
    runtime_module.SmolVLARuntime = FakeRuntime
    try:
        assert runtime_module.main(["--models", "models", "--provider", "cuda"]) == 1
    finally:
        runtime_module.SmolVLARuntime = original
    assert observed["provider"] == "cuda"
    assert observed["trt_fp16"] is False
    assert observed["required_provider"] == "CUDAExecutionProvider"


def test_runtime_trt_cli_requires_trt_provider_and_forwards_fp16_cache():
    observed = {}

    class FakeRuntime:
        def __init__(self, models, provider, engines_dir, trt_fp16):
            observed["models"] = models
            observed["provider"] = provider
            observed["engines_dir"] = engines_dir
            observed["trt_fp16"] = trt_fp16

        def require_provider(self, provider):
            observed["required_provider"] = provider

        def self_test(self):
            return False

    original = runtime_module.SmolVLARuntime
    runtime_module.SmolVLARuntime = FakeRuntime
    try:
        assert runtime_module.main([
            "--models", "models", "--provider", "trt",
            "--engines", "models/engines/ort_trt_fp16", "--trt-fp16",
        ]) == 1
    finally:
        runtime_module.SmolVLARuntime = original
    assert observed == {
        "models": "models",
        "provider": "trt",
        "engines_dir": "models/engines/ort_trt_fp16",
        "trt_fp16": True,
        "required_provider": "TensorrtExecutionProvider",
    }


def test_trt_engine_cache_uses_model_local_precision_name():
    models = Path("/models/fixed_task/onnx")
    assert SmolVLARuntime.default_trt_engine_cache_dir(models, trt_fp16=False) == (
        models / "engines" / "ort_trt_fp32"
    )
    assert SmolVLARuntime.default_trt_engine_cache_dir(models, trt_fp16=True) == (
        models / "engines" / "ort_trt_fp16"
    )


def test_runtime_trt_uses_ort_cache_then_cuda_fallback(tmp_path):
    created = []

    class FakeSession:
        def get_providers(self):
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider"]

    class FakeOrt:
        def get_available_providers(self):
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider"]

        def InferenceSession(self, model, options, providers):
            created.append((Path(model).name, options, providers))
            return FakeSession()

    runtime = SmolVLARuntime.__new__(SmolVLARuntime)
    runtime.models_dir = tmp_path / "onnx"
    runtime.models_dir.mkdir()
    runtime.ort = FakeOrt()
    runtime.sess_opts = object()

    runtime._load_ort("trt", engines_dir=None, trt_fp16=True)

    expected_cache = runtime.models_dir / "engines" / "ort_trt_fp16"
    assert expected_cache.is_dir()
    assert [item[0] for item in created] == ["g1_prefix.onnx", "g2_denoise.onnx"]
    providers = created[0][2]
    assert providers[0][0] == "TensorrtExecutionProvider"
    assert providers[0][1]["trt_engine_cache_enable"] is True
    assert providers[0][1]["trt_engine_cache_path"] == str(expected_cache)
    assert providers[0][1]["trt_fp16_enable"] is True
    assert providers[1][0] == "CUDAExecutionProvider"
    assert providers[2] == "CPUExecutionProvider"


if __name__ == "__main__":
    test_cuda_library_dirs_use_conda_site_packages()
    test_child_environment_prepends_without_mutating_parent()
    test_child_environment_falls_back_to_the_running_interpreter_prefix()
    test_require_provider_rejects_cpu_fallback_for_either_graph()
    test_runtime_cuda_cli_requires_provider_and_returns_nonzero_on_bad_self_test()
    print("PASS CUDA child environment")
