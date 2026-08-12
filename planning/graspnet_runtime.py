"""Non-ROS bridge to the repository's existing RealSense GraspNet checkpoint.

The checkpoint lives in ``Elite_ros/src/GraspNet_ros`` and is deliberately
referenced in place.  This module never downloads, copies, or extracts it.
Heavy GraspNet imports are deferred until :meth:`GraspNetRuntime.load`, so
asset and point-cloud checks remain usable in the lightweight MuJoCo setup.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from typing import Any
import zipfile

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_GRASPNET_ROOT = WORKSPACE_ROOT / "Elite_ros" / "src" / "GraspNet_ros"


@dataclass(frozen=True)
class GraspNetConfig:
    """Paths and inference dimensions for the existing RealSense checkpoint."""

    root: Path = DEFAULT_GRASPNET_ROOT
    checkpoint: Path | None = None
    num_points: int = 20_000
    num_view: int = 300
    device: str = "cuda:0"

    @property
    def checkpoint_path(self) -> Path:
        return self.checkpoint or self.root / "checkpoint-rs.tar"


def verify_graspnet_assets(config: GraspNetConfig = GraspNetConfig()) -> dict[str, Any]:
    """Validate the in-place model assets without importing Torch or GraspNet."""
    required = (
        config.root / "models" / "graspnet.py",
        config.root / "utils" / "collision_detector.py",
        config.root / "dataset" / "graspnet_dataset.py",
        config.root / "graspnetAPI",
        config.checkpoint_path,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("missing GraspNet assets: " + ", ".join(missing))
    if not zipfile.is_zipfile(config.checkpoint_path):
        raise ValueError(
            f"checkpoint is not a PyTorch ZIP checkpoint: {config.checkpoint_path}"
        )
    return {
        "root": config.root,
        "checkpoint": config.checkpoint_path,
        "checkpoint_bytes": config.checkpoint_path.stat().st_size,
        "copies_checkpoint": False,
    }


def _valid_mask(depth_m: np.ndarray, workspace_mask: np.ndarray | None) -> np.ndarray:
    mask = np.isfinite(depth_m) & (depth_m > 0.0)
    if workspace_mask is not None:
        if workspace_mask.shape != depth_m.shape:
            raise ValueError("workspace_mask must have the same HxW shape as depth_m")
        mask &= np.asarray(workspace_mask, dtype=bool)
    return mask


def point_cloud_from_depth(
    depth_m: np.ndarray,
    intrinsic: np.ndarray,
    *,
    workspace_mask: np.ndarray | None = None,
    num_points: int | None = 20_000,
    seed: int | None = None,
) -> np.ndarray:
    """Back-project metric RealSense depth into a fixed-size XYZ point cloud.

    ``depth_m`` must already be in metres.  The result is sampled with
    replacement only when the valid target cloud is smaller than ``num_points``
    to match the original GraspNet demo's input contract. Pass ``None`` to
    retain every valid point, for example when a semantic mask is used only to
    filter candidates after scene-level GraspNet inference.
    """
    depth_m = np.asarray(depth_m, dtype=np.float32)
    intrinsic = np.asarray(intrinsic, dtype=np.float32)
    if depth_m.ndim != 2:
        raise ValueError("depth_m must be a two-dimensional HxW array")
    if intrinsic.shape != (3, 3):
        raise ValueError("intrinsic must have shape (3, 3)")
    if num_points is not None and num_points <= 0:
        raise ValueError("num_points must be positive")
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("intrinsic focal lengths must be positive")

    mask = _valid_mask(depth_m, workspace_mask)
    v, u = np.nonzero(mask)
    if len(u) == 0:
        raise ValueError("no valid depth points remain after workspace masking")
    z = depth_m[v, u]
    cloud = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z)).astype(
        np.float32, copy=False
    )
    if num_points is None:
        return cloud
    rng = np.random.default_rng(seed)
    sample_indices = rng.choice(len(cloud), size=num_points, replace=len(cloud) < num_points)
    return cloud[sample_indices]


def nms_grasp_candidates(
    candidates: np.ndarray,
    *,
    translation_threshold_m: float = 0.03,
    rotation_threshold_rad: float = np.pi / 6.0,
) -> np.ndarray:
    """Deduplicate raw ``(N, 17)`` GraspNet candidates with ``grasp_nms``.

    This deliberately installs only the small NMS extension rather than the
    heavyweight graspnetAPI evaluation and visualisation package.  Callers
    should still collision-check and IK-check the returned candidates before
    selecting a real-robot target.
    """
    candidates = np.asarray(candidates, dtype=np.float32)
    if candidates.ndim != 2 or candidates.shape[1] != 17:
        raise ValueError("candidates must have shape (N, 17)")
    if translation_threshold_m <= 0.0 or rotation_threshold_rad <= 0.0:
        raise ValueError("NMS thresholds must be positive")
    try:
        from grasp_nms import nms_grasp
    except ImportError as exc:
        raise RuntimeError(
            "grasp_nms is not installed; run setup_graspnet_runtime_env.sh"
        ) from exc
    return np.asarray(
        nms_grasp(candidates, float(translation_threshold_m), float(rotation_threshold_rad)),
        dtype=np.float32,
    )


def collision_free_grasp_candidates(
    candidates: np.ndarray,
    scene_cloud: np.ndarray,
    *,
    voxel_size_m: float = 0.005,
    approach_distance_m: float = 0.05,
    collision_threshold: float = 0.02,
) -> np.ndarray:
    """Return a boolean mask for GraspNet's model-free collision test.

    This is the upstream ``ModelFreeCollisionDetector`` geometry expressed in
    NumPy, so the runtime need not install the full graspnetAPI evaluation
    stack.  It rejects predicted fingers/base/approach volumes intersecting
    scene depth points, while retaining points in the open gripper interior
    (the intended object).  It is a *pre-filter*, not a replacement for the
    MuJoCo trajectory contact gate or real-robot collision checking.
    """
    grasps = np.asarray(candidates, dtype=np.float32)
    points = np.asarray(scene_cloud, dtype=np.float32)
    if grasps.ndim != 2 or grasps.shape[1] != 17:
        raise ValueError("candidates must have shape (N, 17)")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("scene_cloud must have shape (N, 3)")
    if voxel_size_m <= 0.0 or approach_distance_m <= 0.0 or collision_threshold < 0.0:
        raise ValueError("collision parameters must be positive (threshold may be zero)")
    if len(grasps) == 0:
        return np.empty(0, dtype=bool)
    if len(points) == 0:
        return np.ones(len(grasps), dtype=bool)

    # Equivalent to Open3D voxel downsampling for collision-volume density;
    # keeping one point per occupied cell makes duplicated 20k input samples
    # harmless and avoids importing Open3D in the core bridge.
    voxel_keys = np.floor(points / voxel_size_m).astype(np.int64)
    _, unique_indices = np.unique(voxel_keys, axis=0, return_index=True)
    points = points[np.sort(unique_indices)]

    finger_width = 0.032
    finger_length = 0.045
    approach_distance = max(approach_distance_m, finger_width)
    safe = np.ones(len(grasps), dtype=bool)
    for index, grasp in enumerate(grasps):
        width, height, depth = float(grasp[1]), float(grasp[2]), float(grasp[3])
        if width <= 0.0 or height <= 0.0 or depth <= 0.0:
            safe[index] = False
            continue
        rotation = grasp[4:13].reshape(3, 3)
        target = (points - grasp[13:16]) @ rotation
        height_mask = (target[:, 2] > -height / 2.0) & (target[:, 2] < height / 2.0)
        in_finger_depth = (target[:, 0] > depth - finger_length) & (target[:, 0] < depth)
        left = in_finger_depth & (target[:, 1] > -(width / 2.0 + finger_width)) & (target[:, 1] < -width / 2.0)
        right = in_finger_depth & (target[:, 1] < (width / 2.0 + finger_width)) & (target[:, 1] > width / 2.0)
        bottom = (
            (target[:, 0] <= depth - finger_length)
            & (target[:, 0] > depth - finger_length - finger_width)
            & (target[:, 1] > -(width / 2.0 + finger_width))
            & (target[:, 1] < (width / 2.0 + finger_width))
        )
        approach = (
            (target[:, 0] <= depth - finger_length - finger_width)
            & (target[:, 0] > depth - finger_length - finger_width - approach_distance)
            & (target[:, 1] > -(width / 2.0 + finger_width))
            & (target[:, 1] < (width / 2.0 + finger_width))
        )
        collision_count = np.count_nonzero(height_mask & (left | right | bottom | approach))
        volume = (
            2.0 * height * finger_length * finger_width
            + height * (width + 2.0 * finger_width) * finger_width
            + height * (width + 2.0 * finger_width) * approach_distance
        )
        collision_iou = collision_count / (volume / voxel_size_m**3 + 1e-6)
        safe[index] = collision_iou <= collision_threshold
    return safe


class GraspNetRuntime:
    """Lazily loaded GraspNet inference model using an in-place checkpoint."""

    def __init__(self, config: GraspNetConfig = GraspNetConfig()):
        self.config = config
        self._torch: Any | None = None
        self._model: Any | None = None
        self._pred_decode: Any | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def dependency_report(self) -> dict[str, bool]:
        """Report dependencies without importing CUDA extensions or allocating GPU memory."""
        return {
            name: importlib.util.find_spec(name) is not None
            for name in ("torch", "open3d", "scipy")
        }

    def load(self) -> "GraspNetRuntime":
        """Load the existing checkpoint; no download or checkpoint copy occurs."""
        verify_graspnet_assets(self.config)
        if self.loaded:
            return self
        missing = [name for name, present in self.dependency_report().items() if not present]
        if missing:
            raise RuntimeError("GraspNet runtime dependencies missing: " + ", ".join(missing))

        for path in (
            self.config.root / "models",
            self.config.root / "dataset",
            self.config.root / "utils",
            self.config.root / "graspnetAPI",
        ):
            path_string = str(path)
            if path_string not in sys.path:
                sys.path.insert(0, path_string)

        import torch  # Imported only after the lightweight checks above.
        from graspnet import GraspNet, pred_decode

        device = torch.device(self.config.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable; do not run this 20k-point GraspNet model on CPU. "
                "Use a CUDA-enabled GraspNet environment."
            )
        model = GraspNet(
            input_feature_dim=0,
            num_view=self.config.num_view,
            num_angle=12,
            num_depth=4,
            cylinder_radius=0.05,
            hmin=-0.02,
            hmax_list=[0.01, 0.02, 0.03, 0.04],
            is_training=False,
        ).to(device)
        checkpoint = torch.load(self.config.checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        self._torch = torch
        self._model = model
        self._pred_decode = pred_decode
        return self

    def infer(self, point_cloud: np.ndarray) -> np.ndarray:
        """Return raw GraspNet candidates for an XYZ ``(num_points, 3)`` cloud."""
        if not self.loaded:
            raise RuntimeError("call load() before infer()")
        point_cloud = np.asarray(point_cloud, dtype=np.float32)
        if point_cloud.shape != (self.config.num_points, 3):
            raise ValueError(
                f"point_cloud must have shape ({self.config.num_points}, 3), got {point_cloud.shape}"
            )
        assert self._torch is not None and self._model is not None and self._pred_decode is not None
        device = next(self._model.parameters()).device
        end_points = {"point_clouds": self._torch.from_numpy(point_cloud[None]).to(device)}
        with self._torch.no_grad():
            predictions = self._pred_decode(self._model(end_points))[0]
        return predictions.detach().cpu().numpy()
