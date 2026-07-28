# Graph Report - /home/kaly-guo/CodeSpcae/gello_teleop  (2026-07-26)

## Corpus Check
- Corpus is ~31,362 words - fits in a single context window. You may not need a graph.

## Summary
- 194 nodes · 274 edges · 10 communities (8 shown, 2 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 24 edges (avg confidence: 0.85)
- Token cost: 58,162 input · 0 output

## Community Hubs (Navigation)
- PickPlace Controller State Machine
- GELLO Dynamixel Driver
- Documentation & Concepts
- Gymnasium RL Environment
- Pick-and-Place Teleop
- Gamepad Teleop Control
- Handover: BC+PPO Roadmap & Troubleshooting
- CLAUDE.md: Coordinates & Hardware Reference
- Enums & Module Constants
- UR5e Joint Documentation

## God Nodes (most connected - your core abstractions)
1. `PickPlaceController` - 20 edges
2. `GelloArm` - 18 edges
3. `PickPlaceEnv` - 14 edges
4. `PickPlaceTeleop` - 14 edges
5. `gello_teleop.py - Main Teleoperation Program` - 13 edges
6. `GamepadTeleop` - 10 edges
7. `GelloTeleop` - 7 edges
8. `Robotiq 2F-85 Gripper Integration` - 6 edges
9. `PickPlaceController - State Machine Controller` - 6 edges
10. `gello_driver.py - Dynamixel Hardware Driver` - 5 edges

## Surprising Connections (you probably didn't know these)
- `MuJoCo Simulation Window Screenshot` --conceptually_related_to--> `gello_teleop.py - Main Teleoperation Program`  [AMBIGUOUS]
  screenshot.png → .agents/gello-teleop.md
- `Robotiq 2F-85 Gripper Integration` --semantically_similar_to--> `gripper_2f85.xml - Robotiq 2F-85 Model`  [INFERRED] [semantically similar]
  .agents/gello-teleop.md → CLAUDE.md
- `scene_desktop_pick_place.xml - Desktop Pick-Place Scene` --semantically_similar_to--> `scene_ur5e_gripper.xml - MuJoCo UR5e Scene`  [INFERRED] [semantically similar]
  HANDOVER.md → .agents/gello-teleop.md
- `Robotiq 2F-85 Control Interface (ctrl=0 open, ctrl=255 close)` --semantically_similar_to--> `Robotiq 2F-85 Gripper Integration`  [INFERRED] [semantically similar]
  OPERATION.md → .agents/gello-teleop.md
- `pick_place_teleop.py - GELLO Teleop for Pick-and-Place` --semantically_similar_to--> `gello_teleop.py - Main Teleoperation Program`  [INFERRED] [semantically similar]
  HANDOVER.md → .agents/gello-teleop.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Safety Alignment Three-Phase Flow** — _agents_gello_teleop_safety_alignment, CLAUDE_teleop_flow_phases, TROUBLESHOOTING_safety_alignment_drift [INFERRED 0.85]
- **Robotiq 2F-85 Gripper Cross-Cutting Concern** — _agents_gello_teleop_robotiq_2f85, CLAUDE_gripper_2f85_xml, OPERATION_robotiq_control, CLAUDE_reparenting_mechanism [INFERRED 0.85]
- **Pick-and-Place Phase A to Phase B Roadmap** — HANDOVER_pick_place_project, HANDOVER_pickplacecontroller, HANDOVER_behavior_cloning, HANDOVER_ppo_finetuning, HANDOVER_pick_place_env [EXTRACTED 1.00]

## Communities (10 total, 2 thin omitted)

### Community 0 - "PickPlace Controller State Machine"
Cohesion: 0.10
Nodes (18): PickPlaceController, End-effector world position (gripper_pinch = between fingers)., Set arm joint positions, clipped to joint limits., 6×n Jacobian at attachment_site, sliced to arm DoFs., DLS IK: desired EE delta (world) → joint deltas., Object body world position (from free joint qpos)., Object center Z accounting for collision geom offset., Place object at random position on table. (+10 more)

### Community 1 - "GELLO Dynamixel Driver"
Cohesion: 0.07
Nodes (18): GelloArm, GELLO arm driver using Dynamixel SDK.  Reads joint positions from backdriven Dyn, Set operating mode for motors.         Modes: 1=velocity, 3=position, 4=extended, Read raw encoder ticks from all motors. Returns list of ints.          Reuses th, Read joint angles in radians with calibration applied, normalized to [-pi, pi]., Ping a motor to check if it responds., Scan for motors on the bus., Driver for reading joint positions from a GELLO arm. (+10 more)

### Community 2 - "Documentation & Concepts"
Cohesion: 0.11
Nodes (26): GELLO-to-UR5e Joint Mapping (1:1, 60Hz, alpha=0.03), Teleop Flow Phases (WAITING, RAMPING, TELEOP), gamepad_teleop.py - Gamepad Teleoperation, pick_place_teleop.py - GELLO Teleop for Pick-and-Place, MuJoCo Simulation State Dump (UR5e at Home), UR5e 6-DOF Kinematic Chain (8 Bodies), MuJoCo Window Creation Error, GELLO Zero-Position Calibration Procedure (+18 more)

### Community 3 - "Gymnasium RL Environment"
Cohesion: 0.12
Nodes (11): PickPlaceEnv, Gymnasium RL Environment: MuJoCo Desktop Pick-and-Place  UR5e + Robotiq 2F-85 +, Get 6x6 end-effector Jacobian at attachment_site (body-centered)., DLS IK: delta end-effector position → delta joint angles., Get end-effector world position (attachment_site)., Get end-effector orientation as quaternion [w, x, y, z]., Build flat observation vector., Staged pick-and-place reward. (+3 more)

### Community 4 - "Pick-and-Place Teleop"
Cohesion: 0.12
Nodes (12): PickPlaceTeleop, Connect to physical GELLO arm., GELLO joint angles → UR5e target qpos., Scatter all objects to random positions on the table., Reset all objects to their initial positions., Teleport object to just below the gripper pinch site., Get world position of an object., Check if any object is near the gripper pinch site. (+4 more)

### Community 5 - "Gamepad Teleop Control"
Cohesion: 0.13
Nodes (12): apply_deadzone(), GamepadTeleop, Gamepad → MuJoCo UR5e Cartesian Teleoperation  Reads a gamepad (Xbox / PS / stan, Initialize pygame and detect the first joystick., Process pygame events. Returns dict with toggle flags., Read joystick axes, hat, and return structured velocity commands.          Retur, Compute the 6×6 Jacobian at the attachment_site (tool flange).          Returns, Damped Least Squares IK.          Solves  dq = Jᵀ (J Jᵀ + λ²I)⁻¹ dx  for the joi (+4 more)

### Community 6 - "Handover: BC+PPO Roadmap & Troubleshooting"
Cohesion: 0.16
Nodes (17): Behavior Cloning Strategy (BC -> PPO), Bin Detection via Object Bottom-Z Check, DLS IK Servo Control with Jacobian at attachment_site, Domain Randomization for Sim-to-Real Transfer, gripper_pinch Jacobian Zero Issue, Kinematic Attachment (Motion-Based Grasping), pick_place_env.py - Gymnasium RL Environment, Pick-and-Place Project (Phase A + Phase B) (+9 more)

### Community 7 - "CLAUDE.md: Coordinates & Hardware Reference"
Cohesion: 0.33
Nodes (7): wrist_3_link Coordinate System at UR5E_HOME, Intel RealSense D435i Wrist-Mounted Camera, gripper_2f85.xml - Robotiq 2F-85 Model, MuJoCo Quaternion Composition Rules, realsense_d435i.xml - D435i Camera Model, Re-parenting Mechanism (Dynamic MjModel Modification), D435i Camera Specifications (640x480, 42deg FOV)

## Ambiguous Edges - Review These
- `gello_teleop.py - Main Teleoperation Program` → `MuJoCo Simulation Window Screenshot`  [AMBIGUOUS]
  screenshot.png · relation: conceptually_related_to

## Knowledge Gaps
- **16 isolated node(s):** `Dynamixel Motor Configuration (6x XL330/XC330)`, `realsense_d435i.xml - D435i Camera Model`, `Demonstration Recording Format (.pkl)`, `gamepad_teleop.py - Gamepad Teleoperation`, `MuJoCo Simulation State Dump (UR5e at Home)` (+11 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `gello_teleop.py - Main Teleoperation Program` and `MuJoCo Simulation Window Screenshot`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **Why does `GelloArm` connect `GELLO Dynamixel Driver` to `Pick-and-Place Teleop`?**
  _High betweenness centrality (0.064) - this node is a cross-community bridge._
- **Why does `PickPlaceTeleop` connect `Pick-and-Place Teleop` to `GELLO Dynamixel Driver`?**
  _High betweenness centrality (0.048) - this node is a cross-community bridge._
- **Why does `gello_teleop.py - Main Teleoperation Program` connect `Documentation & Concepts` to `Handover: BC+PPO Roadmap & Troubleshooting`?**
  _High betweenness centrality (0.036) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `GelloArm` (e.g. with `GelloTeleop` and `PickPlaceTeleop`) actually correct?**
  _`GelloArm` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 4 inferred relationships involving `gello_teleop.py - Main Teleoperation Program` (e.g. with `pick_place_teleop.py - GELLO Teleop for Pick-and-Place` and `UR5e 6-DOF Kinematic Chain (8 Bodies)`) actually correct?**
  _`gello_teleop.py - Main Teleoperation Program` has 4 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Dynamixel Motor Configuration (6x XL330/XC330)`, `realsense_d435i.xml - D435i Camera Model`, `Demonstration Recording Format (.pkl)` to the rest of the system?**
  _16 weakly-connected nodes found - possible documentation gaps or missing edges._