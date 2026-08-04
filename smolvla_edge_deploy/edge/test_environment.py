"""Offline contracts for the CUDA child-process environment."""

from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from smolvla_edge_deploy.edge.environment import (
    cuda_child_environment,
    cuda_library_dirs,
)
from smolvla_edge_deploy.edge.runtime import SmolVLARuntime


def test_cuda_library_dirs_use_conda_site_packages():
    root = Path("/opt/conda/envs/smolvla")
    cublas, cudnn = cuda_library_dirs(root, (3, 12))
    assert cublas == root / "lib/python3.12/site-packages/nvidia/cu13/lib"
    assert cudnn == root / "lib/python3.12/site-packages/nvidia/cudnn/lib"


def test_child_environment_prepends_without_mutating_parent():
    base = {"LD_LIBRARY_PATH": "/existing", "KEEP": "yes"}
    result = cuda_child_environment(base, Path("/opt/conda/envs/smolvla"))
    assert result["KEEP"] == "yes"
    assert result["LD_LIBRARY_PATH"].endswith(":/existing")
    assert base["LD_LIBRARY_PATH"] == "/existing"


def test_require_provider_rejects_cpu_fallback():
    class FakeSession:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    runtime = SmolVLARuntime.__new__(SmolVLARuntime)
    runtime.sess_g1 = FakeSession()
    try:
        runtime.require_provider("CUDAExecutionProvider")
    except RuntimeError as exc:
        assert "CPUExecutionProvider" in str(exc)
    else:
        raise AssertionError("CPU fallback must be rejected")


if __name__ == "__main__":
    test_cuda_library_dirs_use_conda_site_packages()
    test_child_environment_prepends_without_mutating_parent()
    test_require_provider_rejects_cpu_fallback()
    print("PASS CUDA child environment")
