"""Shared task metadata for the desktop fruit pick-and-place benchmark.

The XML scene contains only geometry.  Planning, reward calculation and
success checks must use this module rather than duplicate fruit-specific
dimensions in several controllers.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class FruitSpec:
    """Geometry values expressed in the fruit body's free-joint frame."""

    name: str
    spawn_z: float
    grasp_center_z_offset: float
    bottom_z_offset: float
    mass_kg: float
    grasp_width_m: float
    spawn_quat_wxyz: tuple[float, float, float, float]


# The table top is at z=0.615 m.  Spawn positions leave a small settling
# clearance and match the primitive collision geometry in the XML scene.
# ISO 216 A4: short edge × long edge.  The two task regions mirror around the
# robot's X=0 centreline: banana on the right, placement box on the left.
A4_SHORT_EDGE_M = 0.210
A4_LONG_EDGE_M = 0.297
A4_HALF_SIZE_XY = (A4_SHORT_EDGE_M / 2.0, A4_LONG_EDGE_M / 2.0)
BANANA_A4_CENTER_XY = (0.250, -0.450)
BANANA_SPAWN_X_RANGE = (
    BANANA_A4_CENTER_XY[0] - A4_HALF_SIZE_XY[0],
    BANANA_A4_CENTER_XY[0] + A4_HALF_SIZE_XY[0],
)
BANANA_SPAWN_Y_RANGE = (
    BANANA_A4_CENTER_XY[1] - A4_HALF_SIZE_XY[1],
    BANANA_A4_CENTER_XY[1] + A4_HALF_SIZE_XY[1],
)
TARGET_BIN_CENTER_XY = (-BANANA_A4_CENTER_XY[0], BANANA_A4_CENTER_XY[1])
TARGET_BIN_INNER_HALF_SIZE_XY = A4_HALF_SIZE_XY


FRUIT_SPECS = {
    "banana": FruitSpec(
        name="banana",
        spawn_z=0.655,
        grasp_center_z_offset=0.016,
        bottom_z_offset=0.016,
        mass_kg=0.12,
        grasp_width_m=0.034,
        # 90° about Z: banana's long axis lies along A4's long Y edge.
        spawn_quat_wxyz=(0.70710678, 0.0, 0.0, 0.70710678),
    ),
}

FRUIT_NAMES = tuple(FRUIT_SPECS)


def fruit_spec(name: str) -> FruitSpec:
    """Return a validated task specification for a scene fruit body."""
    try:
        return FRUIT_SPECS[name]
    except KeyError as exc:
        raise ValueError(f"unknown fruit {name!r}; expected one of {FRUIT_NAMES}") from exc
