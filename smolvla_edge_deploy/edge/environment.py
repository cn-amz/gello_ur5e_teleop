"""CUDA dynamic-library setup for isolated inference child processes."""

from contextlib import contextmanager
import os
from pathlib import Path
import sys
from typing import Mapping


def cuda_library_dirs(
    conda_prefix: Path, python_version: tuple[int, int]
) -> tuple[Path, Path]:
    """Return the CUDA 13 and cuDNN 9 library directories in one Conda env."""
    python_tag = f"python{python_version[0]}.{python_version[1]}"
    nvidia_root = conda_prefix / "lib" / python_tag / "site-packages" / "nvidia"
    return nvidia_root / "cu13" / "lib", nvidia_root / "cudnn" / "lib"


def tensorrt_library_dir(
    conda_prefix: Path, python_version: tuple[int, int]
) -> Path:
    """Return the TensorRT pip-wheel library directory in one Conda env."""
    python_tag = f"python{python_version[0]}.{python_version[1]}"
    return conda_prefix / "lib" / python_tag / "site-packages" / "tensorrt_libs"


def cuda_child_environment(
    base: Mapping[str, str], conda_prefix: Path | None = None
) -> dict[str, str]:
    """Copy *base* and prepend the local CUDA libraries for a child process.

    ``CONDA_PREFIX`` is normally supplied by ``conda activate``.  Falling back
    to ``sys.prefix`` also supports launching with the environment's absolute
    Python path, which is the interpreter the spawned child will use.
    """
    prefix = Path(conda_prefix or base.get("CONDA_PREFIX") or sys.prefix)
    cublas_dir, cudnn_dir = cuda_library_dirs(prefix, sys.version_info[:2])
    trt_dir = tensorrt_library_dir(prefix, sys.version_info[:2])
    result = dict(base)
    inherited = result.get("LD_LIBRARY_PATH", "")
    directories = [str(cublas_dir), str(cudnn_dir), str(trt_dir)]
    if inherited:
        directories.append(inherited)
    result["LD_LIBRARY_PATH"] = ":".join(directories)
    return result


@contextmanager
def temporary_environment(values: Mapping[str, str]):
    """Temporarily install environment values while a child is spawned.

    On Linux, ``LD_LIBRARY_PATH`` is read by the dynamic linker while the
    interpreter starts.  Updating it in a Python child function is too late
    for a later CUDA provider ``dlopen``; callers use this around
    ``Process.start()`` and the parent environment is restored afterwards.
    """
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
