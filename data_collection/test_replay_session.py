"""Offline contracts for raw-session replay timeline loading."""

import json
import xml.etree.ElementTree as ET

import numpy as np

from data_collection.replay_session import (
    _DESKTOP_BASE_POSITION,
    _SCENE_XML,
    load_replay_frames,
    load_runtime_package_frames,
)


def _write_session(root):
    (root / "rgb").mkdir()
    (root / "external_rgb").mkdir()
    np.save(root / "rgb" / "00000000.npy", np.zeros((2, 3, 3), dtype=np.uint8))
    np.save(root / "external_rgb" / "00000001.npy", np.ones((2, 3, 3), dtype=np.uint8))
    events = [
        {"kind": "wrist_d435i_frame", "frame_id": 0, "rgb_path": "rgb/00000000.npy"},
        {"kind": "external_frame", "frame_id": 1, "rgb_path": "external_rgb/00000001.npy"},
        {
            "kind": "control_tick", "engaged": True, "host_timestamp_ns": 100,
            "requested_q_rad": [1, 2, 3, 4, 5, 6],
            "robot": {"q_rad": [6, 5, 4, 3, 2, 1]},
            "gripper_ctrl_0_255": 64,
            "camera_frame_ids": {"wrist_d435i": 0, "external": 1},
        },
        {
            "kind": "control_tick", "engaged": True, "host_timestamp_ns": 200,
            "requested_q_rad": [2, 3, 4, 5, 6, 7],
            "robot": {}, "camera_frame_ids": {},
        },
    ]
    (root / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )


def test_load_replay_frames_uses_measured_state_and_camera_ids(tmp_path):
    _write_session(tmp_path)
    frames = load_replay_frames(tmp_path)
    assert len(frames) == 2
    assert frames[0].elapsed_s == 0.0
    assert frames[1].elapsed_s == 1e-7
    assert frames[0].state_source == "measured"
    assert frames[1].state_source == "requested"
    assert frames[0].q_rad.tolist() == [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    assert frames[0].wrist_rgb_path == tmp_path / "rgb" / "00000000.npy"
    assert frames[0].external_rgb_path == tmp_path / "external_rgb" / "00000001.npy"


def test_load_replay_frames_can_force_requested_targets(tmp_path):
    _write_session(tmp_path)
    frames = load_replay_frames(tmp_path, state_source="requested")
    assert [frame.state_source for frame in frames] == ["requested", "requested"]
    assert frames[0].q_rad.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_desktop_replay_places_the_base_on_the_table_surface():
    root = ET.parse(_SCENE_XML).getroot()
    table_top = root.find(".//geom[@name='table_top']")
    assert table_top is not None
    centre_z = float(table_top.attrib["pos"].split()[2])
    half_thickness = float(table_top.attrib["size"].split()[2])
    assert _DESKTOP_BASE_POSITION.tolist() == [0.0, 0.0, centre_z + half_thickness]


def test_replay_scene_keeps_the_table_but_excludes_pick_place_objects():
    root = ET.parse(_SCENE_XML).getroot()
    body_names = {body.attrib["name"] for body in root.findall(".//worldbody/body")}
    assert {"table"}.issubset(body_names)
    assert not {"bin", "bottle", "cup", "world_axes", "scene_overview_marker"} & body_names


def test_runtime_package_uses_dispatch_measured_state_and_latest_inference_images(tmp_path):
    (tmp_path / "frames" / "cam1").mkdir(parents=True)
    (tmp_path / "frames" / "cam2").mkdir(parents=True)
    for camera in ("cam1", "cam2"):
        for request_id in (1, 2):
            (tmp_path / "frames" / camera / f"{request_id}.jpg").write_bytes(b"jpeg")
    np.savez(
        tmp_path / "control.npz",
        event_type=np.array(["hold", "dispatch", "dispatch"]),
        monotonic_ns=np.array([50, 100, 200], dtype=np.int64),
        measured_q=np.array([[0] * 6, [6, 5, 4, 3, 2, 1], [5, 4, 3, 2, 1, 0]], dtype=np.float32),
        filtered_joint_target=np.array([[0] * 6, [1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]], dtype=np.float32),
        gripper_ctrl=np.array([np.nan, 64.0, 128.0], dtype=np.float32),
    )
    np.savez(
        tmp_path / "inference.npz",
        dispatch_ns=np.array([95, 150], dtype=np.int64),
        image_enqueued=np.array([True, True]),
        cam1_image_path=np.array(["frames/cam1/1.jpg", "frames/cam1/2.jpg"]),
        cam2_image_path=np.array(["frames/cam2/1.jpg", "frames/cam2/2.jpg"]),
    )
    frames = load_runtime_package_frames(tmp_path)
    assert len(frames) == 2
    assert frames[0].elapsed_s == 0.0
    assert frames[1].elapsed_s == 1e-7
    assert frames[0].q_rad.tolist() == [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    assert frames[0].wrist_rgb_path == tmp_path / "frames" / "cam1" / "1.jpg"
    assert frames[1].external_rgb_path == tmp_path / "frames" / "cam2" / "2.jpg"
