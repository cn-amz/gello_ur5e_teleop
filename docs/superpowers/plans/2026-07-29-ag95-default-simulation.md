# AG95 默认仿真与 D435i 标定位姿 Implementation Plan

Goal: 让所有默认仿真入口使用可控 AG95，并令 D435i 光心严格匹配已标定的法兰外参。

Architecture: teleop/sim_mounts.py 集中保存 AG95/D435i 的仿真安装和 Park 光学外参。AG95 保持旧夹爪控制 API，场景文件默认引用 AG95；2F-85 场景完整保留在显式备用文件中。

Tech Stack: Python 3、NumPy、MuJoCo XML、MuJoCo、现有离线测试脚本。

## Global Constraints

- 不修改 RTDE、GELLO、DH 夹爪串口或示教器 TCP。
- 默认场景的夹爪 API 保持 gripper_fingers 与 gripper_pinch。
- D435i 的 d435i_optical_center 等于 Park 法 flange_T_d435i。
- 保留 models/gripper_2f85.xml 和可直接加载的 2F-85 场景。
- 所有改变先有可运行的失败检查，再写实现。

### Task 1: 共享相机与夹爪安装接口

Files:
- Create: teleop/sim_mounts.py
- Modify: teleop/test_ag95_geometry.py
- Modify: models/realsense_d435i.xml

Interfaces:
- Produces: PARK_FLANGE_T_D435I_OPTICAL, mount_calibrated_d435i(model), mount_ag95_at_flange(model)。

- [ ] Step 1: Write failing test: 在 AG95 场景挂载后，flange_to_site(..., d435i_optical_center) 等于 PARK_FLANGE_T_D435I_OPTICAL。
- [ ] Step 2: Run the test using the direct Python test-function command; confirm it fails because mount module/site is absent.
- [ ] Step 3: Implement optical-frame D435 root and shared mount functions.
- [ ] Step 4: Re-run and confirm the transform check passes.
- [ ] Step 5: Commit: git commit -m "feat: mount D435i from calibrated optical extrinsic"

### Task 2: AG95 compatible simulator gripper

Files:
- Modify: models/ag95.xml
- Modify: teleop/test_ag95_geometry.py

Interfaces:
- Produces: actuator gripper_fingers, site gripper_pinch, coupled AG95 finger joints.

- [ ] Step 1: Write failing test: ctrl=0 reaches open master joint, ctrl=255 reaches 0.6524 rad, and gripper_pinch exists.
- [ ] Step 2: Run the test and confirm it fails because the actuator is absent.
- [ ] Step 3: Add a 0..0.6524 rad master joint, mirrored hand joint, URDF mimic-ratio visual chains, and gripper_fingers with ctrlrange 0..255.
- [ ] Step 4: Re-run and confirm the control-range test passes.
- [ ] Step 5: Commit: git commit -m "feat: make AG95 compatible with simulation gripper controls"

### Task 3: Default scene and entry-point migration

Files:
- Modify: scenes/scene_ur5e_gripper.xml
- Modify: scenes/scene_desktop_pick_place.xml
- Create: scenes/scene_ur5e_2f85.xml
- Create: scenes/scene_desktop_pick_place_2f85.xml
- Modify: teleop/gello_teleop.py, teleop/gamepad_teleop.py, teleop/pick_place_teleop.py
- Modify: planning/pick_place_controller.py, planning/pick_place_env.py
- Modify: teleop/real/check_hardware.py
- Modify: teleop/test_ag95_geometry.py

Interfaces:
- Consumes: mount_calibrated_d435i(model), mount_ag95_at_flange(model)。
- Produces: AG95 default models at every existing public simulation entry point.

- [ ] Step 1: Write failing test: default scenes contain ag95_base_link and gripper_fingers; legacy scenes contain gripper_base_mount.
- [ ] Step 2: Run the test and confirm it fails because default scenes still include 2F-85.
- [ ] Step 3: Switch original scene includes to ag95.xml, save exact 2F-85 copies under explicit legacy names, and replace duplicate mount blocks with shared calls.
- [ ] Step 4: Re-run and confirm default/legacy scene checks pass.
- [ ] Step 5: Commit: git commit -m "feat: use AG95 across default simulation entry points"

### Task 4: Documentation and final verification

Files:
- Modify: docs/OPERATION.md
- Modify: teleop/test_ag95_geometry.py

- [ ] Step 1: Write failing documentation test for AG95 default and scene_ur5e_2f85.xml mention.
- [ ] Step 2: Run test and confirm failure.
- [ ] Step 3: Document AG95 default simulation, Park D435i extrinsic, and explicit 2F-85 legacy paths.
- [ ] Step 4: Run all AG95 checks, python teleop/real/run_tests.py, and git diff --check master...HEAD.
- [ ] Step 5: Commit: git commit -m "docs: describe AG95 default simulation"

