# Fruit planning and SmolVLA boundary

`scene_desktop_fruit_pick_place.xml` is the fruit planning/RL scene.  It uses
the same UR5e, AG95 and D435i includes as the existing desktop scene, but it
does not replace `scene_ur5e_gripper.xml`; the latter remains the robot-only
scene for real-hardware FK and TCP safety checks.

`fruit_task.py` is the single source for fruit names, spawn height, grasp
height, bottom height, mass and nominal grasp width.  The task keeps one
banana in a right-side A4 randomisation region and uses a mirrored left-side
A4 target box.  Its primitive shape is a robust collision proxy; when a YCB
visual mesh is introduced, retain the primitive collision geoms.

## Dimensions

The old legacy planner action was four dimensional:

```text
[dx, dy, dz, gripper]
```

The three missing coordinates are *end-effector orientation*:

```text
[dx, dy, dz, droll, dpitch, dyaw, gripper]
```

That is a Cartesian 6D-pose controller, but it is not SmolVLA's deployed
contract.  SmolVLA uses seven joint-space values for both state and action:

```text
[shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3,
 gripper_closedness]
```

The default `PickPlaceEnv(control_mode="smolvla_joint")` action space and
`get_smolvla_state()` now use this exact `(7,)` `float32` layout.  A residual
policy supplies a bounded seven-D delta to `step_residual(reference, residual)`;
the result remains an absolute SmolVLA-format joint action.  Physical dispatch
must still pass only through `RealBackend.step()` and `SafetyFilter`.
