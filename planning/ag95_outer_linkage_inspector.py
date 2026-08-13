"""Standalone dimensional four-bar inspection model for the DH AG95.

This module intentionally does *not* load the fruit scene, the UR5e, a
camera, an RTDE connection, or the runtime AG95 mesh.  It is an explicit
mechanism acceptance fixture made from the AG95 technical drawing: the two
outer links on each side have a base pin and a finger pin, and the two jaw
plates are the opposite sides of parallelogram four-bars.  Therefore the jaw
faces remain parallel at every aperture.

It is a geometry / kinematics fixture only.  Passing this inspection is a
prerequisite for mapping vendor-CAD pin coordinates onto the production AG95
STL hierarchy; it is not a replacement for production collision or contact
dynamics.  The supplied drawing does not state the four pivot centre
distances, so the fixture labels its temporary 65 mm link rather than calling
it a manufacturer value.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import mujoco
import numpy as np


# Explicit dimensions transcribed from the supplied AG95 drawing, in metres.
BASE_WIDTH = 0.067
MECHANISM_HEIGHT = 0.1345
MAX_JAW_GAP = 0.095
# Provisional: only for standalone linkage visualisation, not vendor CAD.
PROVISIONAL_LINK_LENGTH = 0.065
MIN_JAW_GAP = 0.050
JAW_THICKNESS = 0.006
PIN_RADIUS = 0.003
LINK_RADIUS = 0.0045
LINK_LENGTH = PROVISIONAL_LINK_LENGTH
BASE_PIVOT_X = 0.016
LOWER_PIVOT_Z = 0.020
PIVOT_SEPARATION_Z = 0.054


@dataclass(frozen=True)
class Pose:
    """One fully constrained four-bar pose expressed in drawing coordinates."""

    gap: float
    jaw_centres: dict[str, np.ndarray]
    base_pins: dict[str, tuple[np.ndarray, np.ndarray]]
    finger_pins: dict[str, tuple[np.ndarray, np.ndarray]]


def _rotation_from_z(direction: np.ndarray) -> np.ndarray:
    """Return a right-handed matrix that maps a cylinder's +Z to direction."""
    z_axis = np.asarray(direction, dtype=np.float64)
    z_axis /= np.linalg.norm(z_axis)
    reference = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(reference, z_axis))) > 0.95:
        reference = np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(reference, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def _quat_from_rotation(rotation: np.ndarray) -> np.ndarray:
    quaternion = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quaternion, np.asarray(rotation).reshape(-1))
    return quaternion


def solve_pose(gap: float) -> Pose:
    """Solve both mirrored AG95 drawing-side parallelograms for ``gap``.

    Each jaw has two base pins separated by 54 mm and two finger pins with
    exactly the same separation.  The corresponding links have equal length.
    This creates two independent closed parallelograms, so the finger plate
    cannot rotate relative to the base.  ``gap`` is the inner face distance.
    """
    if not MIN_JAW_GAP <= gap <= MAX_JAW_GAP:
        raise ValueError(
            f"gap must lie in [{MIN_JAW_GAP:.3f}, {MAX_JAW_GAP:.3f}] m"
        )

    jaw_centres: dict[str, np.ndarray] = {}
    base_pins: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    finger_pins: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for side, sign in (("left", 1.0), ("right", -1.0)):
        # The plate centre is the inner-face coordinate plus half its width.
        jaw_x = sign * (gap / 2.0 + JAW_THICKNESS / 2.0)
        base_x = sign * BASE_PIVOT_X
        horizontal = jaw_x - base_x
        # Use the elevated, outward-opening branch visible in the supplied
        # drawing.  Both links share exactly this vector.
        vertical = np.sqrt(LINK_LENGTH**2 - horizontal**2)
        lower_base = np.array([base_x, 0.0, LOWER_PIVOT_Z])
        upper_base = lower_base + np.array([0.0, 0.0, PIVOT_SEPARATION_Z])
        lower_finger = lower_base + np.array([horizontal, 0.0, vertical])
        upper_finger = upper_base + np.array([horizontal, 0.0, vertical])
        jaw_centres[side] = (lower_finger + upper_finger) / 2.0
        base_pins[side] = (lower_base, upper_base)
        finger_pins[side] = (lower_finger, upper_finger)
    return Pose(gap, jaw_centres, base_pins, finger_pins)


def _body_xml(name: str, rgba: str, *, geom_type: str, size: str) -> str:
    return (
        f'<body name="{name}" mocap="true">'
        f'<geom type="{geom_type}" size="{size}" rgba="{rgba}" '
        'contype="0" conaffinity="0" group="2"/>'
        '</body>'
    )


def build_model() -> mujoco.MjModel:
    """Build the isolated, non-physical drawing-side inspection model."""
    bodies = [
        _body_xml("ag95_fixture_base", "0.15 0.17 0.20 1", geom_type="box", size="0.0335 0.018 0.010"),
        _body_xml("ag95_fixture_left_jaw", "0.78 0.82 0.92 1", geom_type="box", size="0.003 0.012 0.045"),
        _body_xml("ag95_fixture_right_jaw", "0.78 0.82 0.92 1", geom_type="box", size="0.003 0.012 0.045"),
    ]
    for side in ("left", "right"):
        for level in ("lower", "upper"):
            bodies.append(
                _body_xml(
                    f"ag95_fixture_{side}_{level}_outer_link",
                    "0.10 0.12 0.15 1",
                    geom_type="cylinder",
                    size=f"{LINK_RADIUS} {LINK_LENGTH / 2.0}",
                )
            )
            bodies.append(
                _body_xml(
                    f"ag95_fixture_{side}_{level}_base_pin",
                    "0.10 0.85 0.95 1",
                    geom_type="sphere",
                    size=f"{PIN_RADIUS}",
                )
            )
            bodies.append(
                _body_xml(
                    f"ag95_fixture_{side}_{level}_finger_pin",
                    "0.10 0.85 0.95 1",
                    geom_type="sphere",
                    size=f"{PIN_RADIUS}",
                )
            )
    xml = f"""
    <mujoco model="ag95_outer_linkage_fixture">
      <visual><rgba fog="0.15 0.15 0.15 1"/></visual>
      <worldbody>
        <geom type="plane" size="0.25 0.25 0.01" pos="0 0 -0.012" rgba="0.92 0.92 0.92 1"/>
        {''.join(bodies)}
      </worldbody>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


def _set_mocap_pose(data: mujoco.MjData, model: mujoco.MjModel, body: str,
                    position: np.ndarray, rotation: np.ndarray | None = None) -> None:
    mocap_id = model.body_mocapid[model.body(body).id]
    data.mocap_pos[mocap_id] = position
    data.mocap_quat[mocap_id] = (
        np.array([1.0, 0.0, 0.0, 0.0])
        if rotation is None
        else _quat_from_rotation(rotation)
    )


def apply_pose(model: mujoco.MjModel, data: mujoco.MjData, pose: Pose) -> None:
    """Place all independent fixture bodies at a solved, pin-consistent pose."""
    _set_mocap_pose(data, model, "ag95_fixture_base", np.array([0.0, 0.0, 0.0]))
    for side in ("left", "right"):
        _set_mocap_pose(
            data, model, f"ag95_fixture_{side}_jaw", pose.jaw_centres[side]
        )
        for level, base_pin, finger_pin in zip(
            ("lower", "upper"), pose.base_pins[side], pose.finger_pins[side]
        ):
            _set_mocap_pose(
                data, model, f"ag95_fixture_{side}_{level}_base_pin", base_pin
            )
            _set_mocap_pose(
                data, model, f"ag95_fixture_{side}_{level}_finger_pin", finger_pin
            )
            midpoint = (base_pin + finger_pin) / 2.0
            _set_mocap_pose(
                data,
                model,
                f"ag95_fixture_{side}_{level}_outer_link",
                midpoint,
                _rotation_from_z(finger_pin - base_pin),
            )
    mujoco.mj_forward(model, data)


def validate_pose(pose: Pose) -> None:
    """Check link lengths, two-end pins, and strict jaw parallelism."""
    for side in ("left", "right"):
        lower_base, upper_base = pose.base_pins[side]
        lower_finger, upper_finger = pose.finger_pins[side]
        assert abs(np.linalg.norm(lower_finger - lower_base) - LINK_LENGTH) < 1e-10
        assert abs(np.linalg.norm(upper_finger - upper_base) - LINK_LENGTH) < 1e-10
        assert np.allclose(upper_base - lower_base, upper_finger - lower_finger)
    left = pose.jaw_centres["left"]
    right = pose.jaw_centres["right"]
    assert np.allclose(left[1:], right[1:])
    assert abs((left[0] - right[0]) - (pose.gap + JAW_THICKNESS)) < 1e-10


def run(args: argparse.Namespace) -> None:
    if args.hold_seconds <= 0:
        raise ValueError("--hold-seconds must be positive")
    model = build_model()
    data = mujoco.MjData(model)
    poses = (
        ("OPEN", solve_pose(MAX_JAW_GAP)),
        ("HALF", solve_pose((MAX_JAW_GAP + MIN_JAW_GAP) / 2.0)),
        ("CLOSED", solve_pose(MIN_JAW_GAP)),
    )
    for _, pose in poses:
        validate_pose(pose)

    from mujoco import viewer as mujoco_viewer

    with mujoco_viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        viewer.opt.geomgroup[:] = 0
        viewer.opt.geomgroup[2] = 1
        viewer.cam.lookat[:] = [0.0, 0.0, 0.080]
        viewer.cam.distance = 0.30
        viewer.cam.azimuth = 90.0
        viewer.cam.elevation = -8.0
        for label, pose in poses:
            apply_pose(model, data, pose)
            print(
                f"{label}: inner_gap={pose.gap * 1000:.1f} mm; "
                f"outer_link_length={LINK_LENGTH * 1000:.1f} mm; "
                "four base pins + four finger pins per side are cyan"
            )
            deadline = time.monotonic() + args.hold_seconds
            while viewer.is_running() and time.monotonic() < deadline:
                viewer.sync()
                time.sleep(0.02)
        print("Fixture is now holding the CLOSED pose; close the viewer to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hold-seconds", type=float, default=3.0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
