# AG95 默认仿真与 D435i 标定位姿设计

## 目标

将所有现有默认仿真入口从 Robotiq 2F-85 切换为 AG95，同时保留原有 GELLO J6、
手柄、Pick&Place、规控和 Gym 环境的夹爪控制行为。将腕部 D435i 光心对齐到
已标定的 Park 法 `flange_T_d435i`，不改变任何真机控制、DH 串口或示教器 TCP。

## 默认场景迁移

以下既有默认入口改为加载 AG95：

- `teleop/gello_teleop.py`
- `teleop/gamepad_teleop.py`
- `teleop/pick_place_teleop.py`
- `planning/pick_place_controller.py`
- `planning/pick_place_env.py`
- `teleop/real/check_hardware.py` 的仿真 FK 模型

保留 `models/gripper_2f85.xml`，并将其原有两个场景另存为
`scene_ur5e_2f85.xml` 与 `scene_desktop_pick_place_2f85.xml`，不删除任何旧资产。
原场景文件名继续存在，但内容默认包含 AG95，故既有启动命令无需修改。

## AG95 兼容接口

AG95 模型提供：

- 名为 `gripper_fingers` 的 0–255 控制输入，保持 0=张开、255=闭合。
- 名为 `gripper_pinch` 的两指中点 site，供现有 IK、观测、记录与 TCP 地面检查使用。
- 保持 `0..255` 的既有控制接口；仿真内部将其映射为左右各 `55.497 mm` 的
  对称滑动行程，使末端两片夹爪始终平行，并同步驱动可视与碰撞几何。

因此所有既有控制器保留当前 API，不会误连或改变真机 AG-100/DH 控制器。

## D435i 标定位姿

统一安装模块保存 Park 法的光学外参：

```text
flange_T_d435i_optical =
[[ 0.99992604, -0.01213597,  0.00079320, -0.03375461],
 [ 0.01213212,  0.99991539,  0.00469244, -0.08626110],
 [-0.00085008, -0.00468247,  0.99998868,  0.02309630],
 [ 0,           0,           0,           1         ]]
```

`d435i` 根 body 表示 OpenCV RGB 光学坐标系（X 右、Y 下、Z 前）；其原有可视网格
作为子 body 以固定 40 mm 光心偏移放置。MuJoCo 相机固定使用从 OpenCV 光学坐标到
MuJoCo 渲染相机坐标的 `diag(1, -1, -1)` 旋转，故相机视图和标定光心一致。

## 验收

- 五个默认仿真入口和硬件检查的 FK 模型均包含 AG95、`gripper_fingers`、
  `gripper_pinch`。
- 2F-85 的模型与两个保留场景仍可加载。
- 前向运动学验证 D435i 光心的 flange 相对位姿等于上述 Park 外参。
- AG95 的 0/255 控制可分别到达 URDF 的开/合主指关节端点。
- 现有离线测试门禁继续通过。
