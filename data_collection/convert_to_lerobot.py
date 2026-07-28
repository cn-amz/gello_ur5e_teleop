"""Convert one lossless gello_raw_v2 session into a local LeRobot v3.0 dataset.

Example:
    python data_collection/convert_to_lerobot.py data/session_... \
      --repo-id local/gello_ur5e --root datasets/gello_ur5e --task "pick object"

The converter uses engaged 50 Hz control ticks as the action timeline. Each
tick reuses its latest associated camera frame, which is the correct causal
association for asynchronously sampled RGB-D/UVC sensors.  It deliberately
refuses sessions with missing required streams rather than silently making a
single-camera LeRobot episode.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--repo-id", required=True,
                        help="LeRobot repo id, e.g. local/gello_ur5e")
    parser.add_argument("--root", type=Path, required=True,
                        help="local directory containing the LeRobot dataset")
    parser.add_argument("--task", required=True, help="natural-language task label")
    return parser


def read_events(path):
    events = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))
    return events


def camera_index(events):
    result = {"wrist_d435i": {}, "external": {}}
    for event in events:
        kind = event.get("kind", "")
        if kind == "wrist_d435i_frame":
            result["wrist_d435i"][event["frame_id"]] = event
        elif kind == "external_frame":
            result["external"][event["frame_id"]] = event
    return result


def load_required(path, frame):
    if frame is None:
        return None
    candidate = path / frame["rgb_path"]
    return np.load(candidate) if candidate.exists() else None


def state_and_action(event):
    robot = event.get("robot") or {}
    q = robot.get("q_rad")
    target = event.get("requested_q_rad")
    if q is None or target is None or len(q) != 6 or len(target) != 6:
        return None, None
    measured_gripper = (event.get("gripper") or {}).get("position_0_1000")
    if measured_gripper is None:
        measured_gripper = 1000.0 - float(event.get("gripper_ctrl_0_255", 0.0)) / 255.0 * 1000.0
    command_gripper = float(event.get("gripper_ctrl_0_255", 0.0)) / 255.0
    state = np.asarray([*q, float(measured_gripper) / 1000.0], dtype=np.float32)
    action = np.asarray([*target, command_gripper], dtype=np.float32)
    return state, action


def main(argv=None):
    args = args_parser().parse_args(argv)
    session = args.session.resolve()
    manifest = json.loads((session / "session.json").read_text(encoding="utf-8"))
    events = read_events(session / "events.jsonl")
    indexed = camera_index(events)
    ticks = [event for event in events if event.get("kind") == "control_tick" and event.get("engaged")]
    if not ticks:
        raise SystemExit("session has no engaged control ticks")
    calibration_path = session / "camera_calibration.json"
    if not calibration_path.exists():
        raise SystemExit("missing camera_calibration.json (D435i stream was not recorded)")
    depth_scale_m = json.loads(calibration_path.read_text())["depth_scale_m"]

    # LeRobot imports PyAV at package import time. Keep it lazy so that this
    # script gives a useful message on capture machines before video deps land.
    try:
        from lerobot.datasets import CODEBASE_VERSION
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise SystemExit(
            "LeRobot video support is missing. Install the capture requirements: "
            "python -m pip install -r data_collection/requirements-hardware.txt") from exc
    if CODEBASE_VERSION != "v3.0":
        raise SystemExit(
            f"This converter targets LeRobot v3.0, but installed LeRobot writes "
            f"{CODEBASE_VERSION}. Install the pinned v3-compatible package from "
            "data_collection/requirements-hardware.txt before converting.")

    first_refs = ticks[0].get("camera_frame_ids") or {}
    wrist_first = load_required(session, indexed["wrist_d435i"].get(first_refs.get("wrist_d435i")))
    external_first = load_required(session, indexed["external"].get(first_refs.get("external")))
    if wrist_first is None or external_first is None:
        raise SystemExit("first engaged tick lacks wrist/external RGB; inspect dropped-frame counts")
    depth_first_event = indexed["wrist_d435i"][first_refs["wrist_d435i"]]
    depth_first = np.load(session / depth_first_event["depth_path"])
    h_wrist, w_wrist = wrist_first.shape[:2]
    h_external, w_external = external_first.shape[:2]
    features = {
        "observation.state": {"dtype": "float32", "shape": (7,), "names": None},
        "action": {"dtype": "float32", "shape": (7,), "names": None},
        "observation.images.wrist_rgb": {
            "dtype": "video", "shape": (h_wrist, w_wrist, 3), "names": ["height", "width", "channel"]},
        "observation.images.external_rgb": {
            "dtype": "video", "shape": (h_external, w_external, 3), "names": ["height", "width", "channel"]},
        "observation.images.wrist_depth": {
            "dtype": "video", "shape": (*depth_first.shape, 1), "names": ["height", "width", "channel"],
            "info": {"is_depth_map": True, "depth_unit": "mm"}},
    }
    fps = round(float(manifest["metadata"]["control_frequency_hz"]))
    dataset = LeRobotDataset.create(args.repo_id, fps, features, root=args.root,
                                    robot_type="ur5e_dh_ag100", use_videos=True)
    added, skipped = 0, 0
    for tick in ticks:
        state, action = state_and_action(tick)
        refs = tick.get("camera_frame_ids") or {}
        wrist_event = indexed["wrist_d435i"].get(refs.get("wrist_d435i"))
        external_event = indexed["external"].get(refs.get("external"))
        wrist = load_required(session, wrist_event)
        external = load_required(session, external_event)
        if state is None or wrist is None or external is None or wrist_event is None:
            skipped += 1
            continue
        depth_path = session / wrist_event["depth_path"]
        if not depth_path.exists():
            skipped += 1
            continue
        raw_depth = np.load(depth_path)
        depth_mm = np.clip(np.rint(raw_depth.astype(np.float32) * depth_scale_m * 1000.0),
                           0, np.iinfo(np.uint16).max).astype(np.uint16)[..., None]
        dataset.add_frame({"observation.state": state, "action": action,
                           "observation.images.wrist_rgb": wrist,
                           "observation.images.external_rgb": external,
                           "observation.images.wrist_depth": depth_mm,
                           "task": args.task})
        added += 1
    if not added:
        raise SystemExit("no complete synchronized ticks available for conversion")
    dataset.save_episode()
    dataset.finalize()
    print(f"LeRobot dataset written: {args.root} ({added} frames, {skipped} skipped)")


if __name__ == "__main__":
    main()
