"""Offline TCP and joint-tracking reports for recorded runtime packages.

This module deliberately reads only ``control.npz``.  It neither imports nor
constructs any RTDE, camera, gripper, or inference-worker interface.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import tempfile
from typing import Sequence
from xml.sax.saxutils import escape

import numpy as np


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
_REQUIRED_CONTROL_FIELDS = (
    "event_type",
    "monotonic_ns",
    "raw_action",
    "filtered_joint_target",
    "measured_q",
)
_ZERO_RANGE_PADDING = 0.01


@dataclass(frozen=True)
class DispatchSeries:
    """Recorded dispatch rows, aligned to their first valid RTDE sample."""

    elapsed_s: np.ndarray
    raw_action: np.ndarray
    filtered_joint_target: np.ndarray
    measured_q: np.ndarray


def _validate_control_arrays(control: np.lib.npyio.NpzFile) -> tuple[np.ndarray, ...]:
    missing = [name for name in _REQUIRED_CONTROL_FIELDS if name not in control]
    if missing:
        raise ValueError("control.npz is missing required arrays: " + ", ".join(missing))
    arrays = tuple(np.asarray(control[name]) for name in _REQUIRED_CONTROL_FIELDS)
    event_type, monotonic_ns, raw_action, filtered, measured = arrays
    if event_type.ndim != 1 or monotonic_ns.ndim != 1:
        raise ValueError("event_type and monotonic_ns must be one-dimensional")
    if any(array.ndim == 0 for array in arrays[2:]):
        raise ValueError("control.npz arrays must have the same first dimension")
    count = event_type.shape[0]
    if any(array.shape[0] != count for array in arrays[1:]):
        raise ValueError("control.npz arrays must have the same first dimension")
    if raw_action.ndim != 2 or raw_action.shape[1] < 6:
        raise ValueError("raw_action must have shape (N, >= 6)")
    for name, array in (("filtered_joint_target", filtered), ("measured_q", measured)):
        if array.ndim != 2 or array.shape[1] != 6:
            raise ValueError(f"{name} must have shape (N, 6)")
    try:
        return (
            event_type,
            np.asarray(monotonic_ns, dtype=np.float64),
            np.asarray(raw_action[:, :6], dtype=np.float64),
            np.asarray(filtered, dtype=np.float64),
            np.asarray(measured, dtype=np.float64),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("control.npz numeric arrays must contain numeric values") from exc


def load_dispatch_series(run: Path) -> DispatchSeries:
    """Load finite actual-joint dispatches from a completed runtime package."""
    run = Path(run)
    if not run.is_dir():
        raise ValueError(f"run must be an existing directory: {run}")
    control_path = run / "control.npz"
    if not control_path.is_file():
        raise FileNotFoundError(f"missing control.npz: {control_path}")
    with np.load(control_path, allow_pickle=False) as control:
        event_type, monotonic_ns, raw_action, filtered, measured = _validate_control_arrays(control)

    dispatch = np.asarray(event_type, dtype=str) == "dispatch"
    keep = dispatch & np.isfinite(monotonic_ns) & np.all(np.isfinite(measured), axis=1)
    if not np.any(keep):
        raise ValueError("no finite dispatch measured_q samples")
    retained_times_ns = monotonic_ns[keep]
    return DispatchSeries(
        elapsed_s=(retained_times_ns - retained_times_ns[0]) / 1_000_000_000.0,
        raw_action=raw_action[keep],
        filtered_joint_target=filtered[keep],
        measured_q=measured[keep],
    )


def build_tcp_position_checker():
    """Build the mounted MuJoCo FK checker used by real teleoperation."""
    import mujoco

    from teleop.real.fk import MujocoTcpPositionChecker
    from teleop.sim_mounts import mount_ag95_at_flange, mount_d435i_aligned_to_park

    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    mount_ag95_at_flange(model)
    mount_d435i_aligned_to_park(model)
    joint_qpos_ids = [model.joint(name).qposadr[0] for name in _UR5E_JOINT_NAMES]
    return MujocoTcpPositionChecker(model, joint_qpos_ids, tcp_site="gripper_pinch")


def build_summary(series: DispatchSeries, tcp_xyz_m: np.ndarray) -> dict[str, object]:
    """Return JSON-safe geometric and tracking statistics for a dispatch series."""
    tcp_xyz_m = np.asarray(tcp_xyz_m, dtype=np.float64)
    if tcp_xyz_m.shape != (len(series.elapsed_s), 3):
        raise ValueError("tcp_xyz_m must have shape (N, 3) matching the dispatch series")
    steps = np.linalg.norm(np.diff(tcp_xyz_m, axis=0), axis=1)
    deltas_s = np.diff(series.elapsed_s)
    speeds = steps[deltas_s > 0.0] / deltas_s[deltas_s > 0.0]
    joint_errors = np.abs(series.filtered_joint_target - series.measured_q)
    finite_joint_errors = joint_errors[np.isfinite(joint_errors)]
    return {
        "tcp_sample_count": int(len(tcp_xyz_m)),
        "duration_s": float(series.elapsed_s[-1]) if len(series.elapsed_s) else 0.0,
        "tcp_start_m": [float(value) for value in tcp_xyz_m[0]],
        "tcp_end_m": [float(value) for value in tcp_xyz_m[-1]],
        "tcp_path_length_m": float(np.sum(steps)) if len(steps) else 0.0,
        "tcp_axis_min_m": [float(value) for value in np.min(tcp_xyz_m, axis=0)],
        "tcp_axis_max_m": [float(value) for value in np.max(tcp_xyz_m, axis=0)],
        "tcp_max_step_m": float(np.max(steps)) if len(steps) else 0.0,
        "tcp_p95_step_m": float(np.percentile(steps, 95)) if len(steps) else 0.0,
        "tcp_max_speed_m_s": float(np.max(speeds)) if len(speeds) else 0.0,
        "tcp_p95_speed_m_s": float(np.percentile(speeds, 95)) if len(speeds) else 0.0,
        "joint_abs_error_mean_rad": (
            float(np.mean(finite_joint_errors)) if len(finite_joint_errors) else 0.0
        ),
        "joint_abs_error_p95_rad": (
            float(np.percentile(finite_joint_errors, 95)) if len(finite_joint_errors) else 0.0
        ),
        "joint_abs_error_max_rad": (
            float(np.max(finite_joint_errors)) if len(finite_joint_errors) else 0.0
        ),
    }


def _expanded_range(values: np.ndarray) -> tuple[float, float]:
    finite = np.asarray(values, dtype=np.float64)[np.isfinite(values)]
    if len(finite) == 0:
        return (-1.0, 1.0)
    low, high = float(np.min(finite)), float(np.max(finite))
    if low == high:
        return (low - _ZERO_RANGE_PADDING, high + _ZERO_RANGE_PADDING)
    return (low, high)


def _line_path(points: np.ndarray, mapper) -> str:
    """Return SVG path commands, restarting at each non-finite point gap."""
    commands: list[str] = []
    draw = False
    for point in points:
        if not np.all(np.isfinite(point)):
            draw = False
            continue
        x, y = mapper(float(point[0]), float(point[1]))
        commands.append(f"{'L' if draw else 'M'} {x:.2f} {y:.2f}")
        draw = True
    return " ".join(commands)


def _svg_document(width: int, height: int, title: str, body: list[str]) -> str:
    return "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<title>{escape(title)}</title>',
        *body,
        '</svg>',
        '',
    ])


def render_tcp_trajectory_svg(times_s: np.ndarray, tcp_xyz_m: np.ndarray) -> str:
    """Render base_link TCP position projections and component-time plots."""
    times_s = np.asarray(times_s, dtype=np.float64)
    tcp_xyz_m = np.asarray(tcp_xyz_m, dtype=np.float64)
    body = [
        '<text x="600" y="28" text-anchor="middle" font-family="sans-serif" font-size="20">TCP trajectory in base_link (metres)</text>',
    ]
    colors = ("#d62728", "#2ca02c", "#1f77b4")
    axis_names = ("X", "Y", "Z")

    def projection(first: int, second: int, left: float, top: float) -> None:
        size = 250.0
        x_low, x_high = _expanded_range(tcp_xyz_m[:, first])
        y_low, y_high = _expanded_range(tcp_xyz_m[:, second])
        span = max(x_high - x_low, y_high - y_low)
        x_center, y_center = (x_low + x_high) / 2.0, (y_low + y_high) / 2.0
        x_low, x_high = x_center - span / 2.0, x_center + span / 2.0
        y_low, y_high = y_center - span / 2.0, y_center + span / 2.0

        def mapper(x: float, y: float) -> tuple[float, float]:
            return (left + size * (x - x_low) / span, top + size * (y_high - y) / span)

        points = tcp_xyz_m[:, [first, second]]
        path = _line_path(points, mapper)
        title = f"{axis_names[first]}{axis_names[second]} projection, base_link metres"
        body.extend([
            f'<rect x="{left}" y="{top}" width="{size}" height="{size}" fill="none" stroke="#444"/>',
            f'<text x="{left + size / 2}" y="{top - 10}" text-anchor="middle" font-family="sans-serif" font-size="14">{title}</text>',
            f'<text x="{left + size / 2}" y="{top + size + 18}" text-anchor="middle" font-family="sans-serif" font-size="11">{axis_names[first]} (m, base_link)</text>',
            f'<text x="{left - 28}" y="{top + size / 2}" text-anchor="middle" font-family="sans-serif" font-size="11" transform="rotate(-90 {left - 28} {top + size / 2})">{axis_names[second]} (m, base_link)</text>',
        ])
        if path:
            body.append(f'<path d="{path}" fill="none" stroke="#111" stroke-width="2"/>')
            first_x, first_y = mapper(*points[0])
            last_x, last_y = mapper(*points[-1])
            body.extend([
                f'<circle cx="{first_x:.2f}" cy="{first_y:.2f}" r="4" fill="#2ca02c"/>',
                f'<circle cx="{last_x:.2f}" cy="{last_y:.2f}" r="4" fill="#d62728"/>',
            ])

    projection(0, 1, 70.0, 70.0)
    projection(0, 2, 460.0, 70.0)
    projection(1, 2, 850.0, 70.0)
    time_low, time_high = _expanded_range(times_s)

    for index, (name, color) in enumerate(zip(axis_names, colors)):
        left, top, width, height = 100.0, 390.0 + index * 160.0, 1000.0, 110.0
        value_low, value_high = _expanded_range(tcp_xyz_m[:, index])

        def mapper(x: float, y: float) -> tuple[float, float]:
            return (
                left + width * (x - time_low) / (time_high - time_low),
                top + height * (value_high - y) / (value_high - value_low),
            )

        body.extend([
            f'<rect x="{left}" y="{top}" width="{width}" height="{height}" fill="none" stroke="#444"/>',
            f'<text x="{left - 12}" y="{top + height / 2}" text-anchor="end" font-family="sans-serif" font-size="12">{name} (m, base_link)</text>',
            f'<text x="{left + width / 2}" y="{top + height + 18}" text-anchor="middle" font-family="sans-serif" font-size="11">elapsed seconds</text>',
        ])
        path = _line_path(np.column_stack((times_s, tcp_xyz_m[:, index])), mapper)
        if path:
            body.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
    return _svg_document(1200, 910, "TCP trajectory in base_link metres", body)


def render_joint_tracking_svg(
    times_s: np.ndarray,
    raw_action: np.ndarray,
    filtered: np.ndarray,
    measured: np.ndarray,
) -> str:
    """Render six joint rows, skipping gaps in policy and safety signals."""
    times_s = np.asarray(times_s, dtype=np.float64)
    raw_action = np.asarray(raw_action, dtype=np.float64)
    filtered = np.asarray(filtered, dtype=np.float64)
    measured = np.asarray(measured, dtype=np.float64)
    body = [
        '<text x="600" y="28" text-anchor="middle" font-family="sans-serif" font-size="20">Joint tracking: policy blended, safety filtered, RTDE measured</text>',
        '<text x="600" y="48" text-anchor="middle" font-family="sans-serif" font-size="12">angles in radians; time in elapsed seconds</text>',
    ]
    time_low, time_high = _expanded_range(times_s)
    series = (
        (raw_action, "policy blended", "#1f77b4"),
        (filtered, "safety filtered", "#ff7f0e"),
        (measured, "RTDE measured", "#2ca02c"),
    )
    for joint in range(6):
        left, top, width, height = 150.0, 75.0 + joint * 125.0, 920.0, 85.0
        all_values = np.concatenate([values[:, joint] for values, _, _ in series])
        value_low, value_high = _expanded_range(all_values)

        def mapper(x: float, y: float) -> tuple[float, float]:
            return (
                left + width * (x - time_low) / (time_high - time_low),
                top + height * (value_high - y) / (value_high - value_low),
            )

        body.extend([
            f'<rect x="{left}" y="{top}" width="{width}" height="{height}" fill="none" stroke="#444"/>',
            f'<text x="{left - 10}" y="{top + height / 2}" text-anchor="end" font-family="sans-serif" font-size="12">J{joint + 1} (rad)</text>',
            f'<text x="{left + width / 2}" y="{top + height + 16}" text-anchor="middle" font-family="sans-serif" font-size="10">elapsed seconds</text>',
        ])
        for values, label, color in series:
            path = _line_path(np.column_stack((times_s, values[:, joint])), mapper)
            if path:
                body.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.5" data-label="{label}"/>')
        if joint == 0:
            for index, (_, label, color) in enumerate(series):
                x = left + index * 230.0
                body.extend([
                    f'<line x1="{x}" y1="{top - 14}" x2="{x + 20}" y2="{top - 14}" stroke="{color}" stroke-width="2"/>',
                    f'<text x="{x + 26}" y="{top - 10}" font-family="sans-serif" font-size="11">{label}</text>',
                ])
    return _svg_document(1200, 840, "Joint tracking report", body)


def analyze_run(run: Path, output: Path) -> dict[str, object]:
    """Analyze a recording and atomically publish SVG reports and JSON summary."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    temporary = None
    try:
        series = load_dispatch_series(Path(run))
        checker = build_tcp_position_checker()
        tcp_xyz_m = np.asarray([checker(q) for q in series.measured_q], dtype=np.float64)
        summary = build_summary(series, tcp_xyz_m)
        temporary = Path(tempfile.mkdtemp(dir=output.parent, prefix=f".{output.name}.tmp-"))
        (temporary / "tcp_trajectory.svg").write_text(
            render_tcp_trajectory_svg(series.elapsed_s, tcp_xyz_m), encoding="utf-8"
        )
        (temporary / "joint_tracking.svg").write_text(
            render_joint_tracking_svg(
                series.elapsed_s,
                series.raw_action,
                series.filtered_joint_target,
                series.measured_q,
            ),
            encoding="utf-8",
        )
        (temporary / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(output)
        temporary = None
        return summary
    except Exception:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create offline TCP and joint reports from a runtime package."
    )
    parser.add_argument("--run", type=Path, required=True, help="runtime-package directory")
    parser.add_argument("--output", type=Path, required=True, help="new report directory")
    args = parser.parse_args(argv)
    analyze_run(args.run, args.output)
    for name in ("tcp_trajectory.svg", "joint_tracking.svg", "summary.json"):
        print((args.output.resolve() / name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
