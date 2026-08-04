"""CUDA dynamic-library setup for isolated inference child processes."""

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


def cuda_child_environment(
    base: Mapping[str, str], conda_prefix: Path | None = None
) -> dict[str, str]:
    """Copy *base* and prepend the local CUDA libraries for a child process."""
    prefix = Path(conda_prefix or os.environ["CONDA_PREFIX"])
    cublas_dir, cudnn_dir = cuda_library_dirs(prefix, sys.version_info[:2])
    result = dict(base)
    inherited = result.get("LD_LIBRARY_PATH", "")
    directories = [str(cublas_dir), str(cudnn_dir)]
    if inherited:
        directories.append(inherited)
    result["LD_LIBRARY_PATH"] = ":".join(directories)
    return result
