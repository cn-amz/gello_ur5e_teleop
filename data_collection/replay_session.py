"""Read-only MuJoCo and dual-video replay for recorded robot executions.

The tool reads either a ``data/session_*`` directory or a SmolVLA runtime
diagnostic ``run_*`` package.  It never imports RTDE, opens a serial port, or
commands real hardware.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SCENE_XML = _PROJECT_ROOT / "scenes" / "scene_desktop_replay.xml"
_DEFAULT_EXTERNAL_CALIBRATION = (
    _PROJECT_ROOT / "calibration" / "external_20260729" / "calibration_result.json"
)
_DESKTOP_BASE_POSITION = np.array([0.0, 0.0, 0.615], dtype=np.float64)
_AG95_FINGER_TRAVEL_M = 0.0554969463769
_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


@dataclass(frozen=True)
class ReplayFrame:
    """One control-tick-aligned visual replay sample."""

    elapsed_s: float
    q_rad: np.ndarray
    requested_q_rad: np.ndarray
    gripper_ctrl: float | None
    wrist_rgb_path: Path | None
    external_rgb_path: Path | None
    state_source: str


def _finite_joint_vector(value: Any, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (6,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be six finite joint angles")
    return vector


def _session_file(session: Path, relative_path: str | None) -> Path | None:
    if not relative_path:
        return None
    candidate = (session / relative_path).resolve()
    if session not in candidate.parents or not candidate.is_file():
        return None
    return candidate


def _camera_index(events: list[dict[str, Any]], session: Path) -> dict[str, dict[int, Path]]:
    index = {"wrist_d435i": {}, "external": {}}
    for event in events:
        source = None
        if event.get("kind") == "wrist_d435i_frame":
            source = "wrist_d435i"
        elif event.get("kind") == "external_frame":
            source = "external"
        if source is None:
            continue
        try:
            frame_id = int(event["frame_id"])
        except (KeyError, TypeError, ValueError):
            continue
        path = _session_file(session, event.get("rgb_path"))
        if path is not None:
            index[source][frame_id] = path
    return index


def load_replay_frames(session: str | Path, *, state_source: str = "measured") -> list[ReplayFrame]:
    """Load tick-aligned replay samples without opening any hardware interface."""
    if state_source not in {"measured", "requested"}:
        raise ValueError("state_source must be 'measured' or 'requested'")
    session_path = Path(session).resolve()
    event_path = session_path / "events.jsonl"
    if not event_path.is_file():
        raise FileNotFoundError(f"missing events.jsonl: {event_path}")
    events = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    camera_index = _camera_index(events, session_path)
    samples: list[tuple[int, ReplayFrame]] = []
    for event in events:
        if event.get("kind") != "control_tick" or not event.get("engaged"):
            continue
        try:
            timestamp_ns = int(event["host_timestamp_ns"])
            requested = _finite_joint_vector(event.get("requested_q_rad"), "requested_q_rad")
        except (KeyError, TypeError, ValueError):
            continue
        measured = (event.get("robot") or {}).get("q_rad")
        try:
            actual = _finite_joint_vector(measured, "robot.q_rad")
        except ValueError:
            actual = None
        if state_source == "measured" and actual is not None:
            q_rad, source = actual, "measured"
        else:
            q_rad, source = requested, "requested"
        ids = event.get("camera_frame_ids") or {}
        wrist = camera_index["wrist_d435i"].get(ids.get("wrist_d435i"))
        external = camera_index["external"].get(ids.get("external"))
        control = event.get("gripper_ctrl_0_255")
        gripper = None if control is None else float(control)
        samples.append((timestamp_ns, ReplayFrame(
            elapsed_s=0.0,
            q_rad=q_rad.copy(),
            requested_q_rad=requested.copy(),
            gripper_ctrl=gripper,
            wrist_rgb_path=wrist,
            external_rgb_path=external,
            state_source=source,
        )))
    if not samples:
        raise ValueError("session has no valid engaged control ticks")
    samples.sort(key=lambda item: item[0])
    first_ns = samples[0][0]
    return [ReplayFrame(
        elapsed_s=(timestamp_ns - first_ns) / 1_000_000_000.0,
        q_rad=frame.q_rad,
        requested_q_rad=frame.requested_q_rad,
        gripper_ctrl=frame.gripper_ctrl,
        wrist_rgb_path=frame.wrist_rgb_path,
        external_rgb_path=frame.external_rgb_path,
        state_source=frame.state_source,
    ) for timestamp_ns, frame in samples]


def _runtime_image_index(run: Path) -> tuple[np.ndarray, list[Path | None], list[Path | None]]:
    """Return inference-time-aligned saved VLA camera frames, if present."""
    inference_path = run / "inference.npz"
    if not inference_path.is_file():
        return np.empty(0, dtype=np.int64), [], []
    try:
        with np.load(inference_path, allow_pickle=False) as inference:
            dispatch_ns = np.asarray(inference["dispatch_ns"], dtype=np.int64)
            cam1_paths = np.asarray(inference["cam1_image_path"], dtype=str)
            cam2_paths = np.asarray(inference["cam2_image_path"], dtype=str)
            enqueued = np.asarray(inference["image_enqueued"], dtype=bool)
    except (KeyError, OSError, ValueError) as exc:
        raise ValueError(f"invalid inference.npz: {inference_path}") from exc
    if (dispatch_ns.ndim != 1 or cam1_paths.ndim != 1 or cam2_paths.ndim != 1
            or enqueued.ndim != 1
            or not (len(dispatch_ns) == len(cam1_paths) == len(cam2_paths) == len(enqueued))):
        raise ValueError("inference.npz camera arrays must be equally sized vectors")
    records: list[tuple[int, Path | None, Path | None]] = []
    for timestamp_ns, wrist_relative, external_relative, image_saved in zip(
        dispatch_ns, cam1_paths, cam2_paths, enqueued
    ):
        if timestamp_ns < 0 or not image_saved:
            continue
        records.append((
            int(timestamp_ns),
            _session_file(run, str(wrist_relative)),
            _session_file(run, str(external_relative)),
        ))
    records.sort(key=lambda record: record[0])
    return (
        np.asarray([record[0] for record in records], dtype=np.int64),
        [record[1] for record in records],
        [record[2] for record in records],
    )


def load_runtime_package_frames(run: str | Path, *, state_source: str = "measured") -> list[ReplayFrame]:
    """Load a SmolVLA ``run_*`` package without touching its runtime interfaces."""
    if state_source not in {"measured", "requested"}:
        raise ValueError("state_source must be 'measured' or 'requested'")
    run_path = Path(run).resolve()
    control_path = run_path / "control.npz"
    if not control_path.is_file():
        raise FileNotFoundError(f"missing control.npz: {control_path}")
    try:
        with np.load(control_path, allow_pickle=False) as control:
            event_type = np.asarray(control["event_type"], dtype=str)
            timestamps_ns = np.asarray(control["monotonic_ns"], dtype=np.int64)
            measured_q = np.asarray(control["measured_q"], dtype=np.float64)
            requested_q = np.asarray(control["filtered_joint_target"], dtype=np.float64)
            gripper_ctrl = np.asarray(control["gripper_ctrl"], dtype=np.float64)
    except (KeyError, OSError, ValueError) as exc:
        raise ValueError(f"invalid control.npz: {control_path}") from exc
    count = len(event_type)
    if (event_type.ndim != 1 or timestamps_ns.shape != (count,)
            or measured_q.shape != (count, 6) or requested_q.shape != (count, 6)
            or gripper_ctrl.shape != (count,)):
        raise ValueError("control.npz has incompatible dispatch array shapes")
    image_times, wrist_paths, external_paths = _runtime_image_index(run_path)
    samples: list[tuple[int, ReplayFrame]] = []
    for index, event in enumerate(event_type):
        timestamp_ns = int(timestamps_ns[index])
        if event != "dispatch" or timestamp_ns < 0:
            continue
        try:
            requested = _finite_joint_vector(requested_q[index], "filtered_joint_target")
        except ValueError:
            continue
        try:
            actual = _finite_joint_vector(measured_q[index], "measured_q")
        except ValueError:
            actual = None
        if state_source == "measured" and actual is not None:
            q_rad, source = actual, "measured"
        else:
            q_rad, source = requested, "requested"
        image_index = int(np.searchsorted(image_times, timestamp_ns, side="right") - 1)
        wrist = wrist_paths[image_index] if image_index >= 0 else None
        external = external_paths[image_index] if image_index >= 0 else None
        control = gripper_ctrl[index]
        gripper = float(control) if np.isfinite(control) else None
        samples.append((timestamp_ns, ReplayFrame(
            elapsed_s=0.0,
            q_rad=q_rad.copy(),
            requested_q_rad=requested.copy(),
            gripper_ctrl=gripper,
            wrist_rgb_path=wrist,
            external_rgb_path=external,
            state_source=source,
        )))
    if not samples:
        raise ValueError("runtime package has no valid dispatch samples")
    samples.sort(key=lambda item: item[0])
    first_ns = samples[0][0]
    return [ReplayFrame(
        elapsed_s=(timestamp_ns - first_ns) / 1_000_000_000.0,
        q_rad=frame.q_rad,
        requested_q_rad=frame.requested_q_rad,
        gripper_ctrl=frame.gripper_ctrl,
        wrist_rgb_path=frame.wrist_rgb_path,
        external_rgb_path=frame.external_rgb_path,
        state_source=frame.state_source,
    ) for timestamp_ns, frame in samples]


def load_execution_frames(path: str | Path, *, state_source: str = "measured") -> list[ReplayFrame]:
    """Load either the raw recorder session or a SmolVLA diagnostic package."""
    root = Path(path).resolve()
    if (root / "control.npz").is_file():
        return load_runtime_package_frames(root, state_source=state_source)
    return load_replay_frames(root, state_source=state_source)


def _load_color(path: str | Path | None) -> np.ndarray | None:
    if path is None:
        return None
    path = Path(path)
    if path.suffix == ".npy":
        image = np.load(path, allow_pickle=False)
    else:
        import cv2

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        return None
    return image


def _set_pose(model: Any, data: Any, joint_qpos_ids: list[int],
              gripper_qpos_ids: list[int], frame: ReplayFrame) -> None:
    data.qpos[joint_qpos_ids] = frame.q_rad
    if frame.gripper_ctrl is not None:
        closure = np.clip(frame.gripper_ctrl, 0.0, 255.0) / 255.0
        data.qpos[gripper_qpos_ids] = [
            -closure * _AG95_FINGER_TRAVEL_M,
            closure * _AG95_FINGER_TRAVEL_M,
        ]


def _prepare_desktop_scene(model: Any) -> None:
    """Place the UR5e on the desktop before applying base-relative calibration."""
    base_id = model.body("base").id
    model.body_pos[base_id] = _DESKTOP_BASE_POSITION


def _configure_replay_cameras(model: Any, data: Any, session: Path,
                              external_calibration: Path) -> dict[str, float]:
    from teleop.sim_mounts import (
        configure_external_camera_from_calibration,
        mount_ag95_at_flange,
        mount_d435i_aligned_to_park,
        set_camera_fovy_from_intrinsics,
    )

    mount_ag95_at_flange(model)
    mount_d435i_aligned_to_park(model)
    calibration_path = session / "camera_calibration.json"
    wrist_camera_id = model.camera("d435i_rgb_camera").id
    if calibration_path.is_file():
        wrist = json.loads(calibration_path.read_text(encoding="utf-8"))["color"]
        wrist_fovy = set_camera_fovy_from_intrinsics(
            model,
            "d435i_rgb_camera",
            np.array([[wrist["fx"], 0.0, wrist["ppx"]],
                      [0.0, wrist["fy"], wrist["ppy"]],
                      [0.0, 0.0, 1.0]], dtype=np.float64),
            [wrist["width"], wrist["height"]],
        )
    else:
        wrist_fovy = float(model.cam_fovy[wrist_camera_id])
    external = configure_external_camera_from_calibration(
        model, data, external_calibration
    )
    return {"wrist_fovy_deg": wrist_fovy, "external_fovy_deg": float(external["fovy_deg"])}


def replay_session(session: str | Path, *, external_calibration: str | Path,
                   speed: float = 1.0, sim_camera: str = "external",
                   state_source: str = "measured") -> None:
    """Open a read-only MuJoCo + recorded-video playback UI."""
    if speed <= 0.0:
        raise ValueError("speed must be positive")
    if sim_camera not in {"external", "wrist", "overview", "free"}:
        raise ValueError("sim_camera must be external, wrist, overview, or free")
    import cv2
    import mujoco
    import mujoco.viewer

    session_path = Path(session).resolve()
    frames = load_execution_frames(session_path, state_source=state_source)
    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    _prepare_desktop_scene(model)
    data = mujoco.MjData(model)
    fovs = _configure_replay_cameras(model, data, session_path, Path(external_calibration))
    joint_qpos_ids = [model.joint(name).qposadr[0] for name in _JOINT_NAMES]
    gripper_qpos_ids = [
        model.joint("ag95_right_knuckle").qposadr[0],
        model.joint("ag95_left_knuckle").qposadr[0],
    ]
    fixed_camera = {
        "external": model.camera("external_rgb_camera").id,
        "wrist": model.camera("d435i_rgb_camera").id,
        "overview": model.camera("scene_overview").id,
    }
    camera_modes = ("external", "wrist", "overview", "free")
    camera_request: list[str | None] = [None]

    def key_callback(keycode: int) -> None:
        """Request a viewer-camera change from MuJoCo's UI thread."""
        if keycode in (67, 99):              # C / c
            camera_request[0] = "cycle"
        elif keycode == 49:                  # 1
            camera_request[0] = "external"
        elif keycode == 50:                  # 2
            camera_request[0] = "wrist"
        elif keycode == 51:                  # 3
            camera_request[0] = "overview"
        elif keycode == 52:                  # 4
            camera_request[0] = "free"

    def select_camera(viewer: Any, mode: str) -> None:
        if mode == "free":
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            print("[Camera] Free view")
        else:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = fixed_camera[mode]
            print(f"[Camera] {mode} view")

    cv2.namedWindow("Recorded wrist RGB", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Recorded external RGB", cv2.WINDOW_NORMAL)
    print(
        "[Replay] simulation only; SPACE pauses, ESC/Q exits. "
        "C cycles camera; 1=external, 2=wrist, 3=overview, 4=free. "
        f"state={state_source}, speed={speed:g}x, "
        f"wrist_fovy={fovs['wrist_fovy_deg']:.2f}°, "
        f"external_fovy={fovs['external_fovy_deg']:.2f}°"
    )
    index = 0
    paused = False
    start_wall = time.monotonic()
    pause_started = None
    last_wrist: Path | None = None
    last_external: Path | None = None
    try:
        with mujoco.viewer.launch_passive(
            model, data, show_left_ui=True, show_right_ui=True,
            key_callback=key_callback,
        ) as viewer:
            select_camera(viewer, sim_camera)
            while viewer.is_running():
                requested_camera = camera_request[0]
                if requested_camera is not None:
                    if requested_camera == "cycle":
                        current = camera_modes.index(sim_camera)
                        sim_camera = camera_modes[(current + 1) % len(camera_modes)]
                    else:
                        sim_camera = requested_camera
                    select_camera(viewer, sim_camera)
                    camera_request[0] = None
                if not paused:
                    elapsed = (time.monotonic() - start_wall) * speed
                    while index + 1 < len(frames) and frames[index + 1].elapsed_s <= elapsed:
                        index += 1
                    if index == len(frames) - 1 and elapsed > frames[index].elapsed_s:
                        paused = True
                        pause_started = time.monotonic()
                frame = frames[index]
                _set_pose(model, data, joint_qpos_ids, gripper_qpos_ids, frame)
                mujoco.mj_forward(model, data)
                if frame.wrist_rgb_path != last_wrist:
                    image = _load_color(frame.wrist_rgb_path)
                    if image is not None:
                        cv2.imshow("Recorded wrist RGB", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                    last_wrist = frame.wrist_rgb_path
                if frame.external_rgb_path != last_external:
                    image = _load_color(frame.external_rgb_path)
                    if image is not None:
                        cv2.imshow("Recorded external RGB", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                    last_external = frame.external_rgb_path
                viewer.sync()
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord(" "):
                    paused = not paused
                    if paused:
                        pause_started = time.monotonic()
                    elif pause_started is not None:
                        start_wall += time.monotonic() - pause_started
                        pause_started = None
                time.sleep(0.001)
    finally:
        cv2.destroyAllWindows()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "session", type=Path,
        help="recorded data/session_* directory or SmolVLA diagnostic run_* package",
    )
    parser.add_argument(
        "--external-calibration", type=Path, default=_DEFAULT_EXTERNAL_CALIBRATION,
        help="validated eye-to-hand calibration_result.json",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    parser.add_argument(
        "--sim-camera", choices=("external", "wrist", "overview", "free"), default="external",
        help="initial MuJoCo camera: calibrated external, wrist, overview, or free",
    )
    parser.add_argument(
        "--state-source", choices=("measured", "requested"), default="measured",
        help="use measured robot q when available, or always use requested targets",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    replay_session(
        args.session,
        external_calibration=args.external_calibration,
        speed=args.speed,
        sim_camera=args.sim_camera,
        state_source=args.state_source,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
