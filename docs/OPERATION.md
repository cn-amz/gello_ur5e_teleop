# 操作指南

## 启动

```bash
cd /home/kaly-guo/CodeSpcae/gello_teleop
conda activate mujoco_ur5_py312

# 传统规控（无硬件需求）
python planning/pick_place_controller.py           # 交互模式，按 R 启动
python planning/pick_place_controller.py --auto    # 自动循环
python planning/pick_place_controller.py --record  # 录制示教数据

# 手柄遥操（无硬件需求）
python teleop/gamepad_teleop.py

# GELLO 遥操（需要 GELLO 物理臂 + dynamixel_sdk）
conda activate smolvla_ur5e
python teleop/gello_teleop.py
python teleop/pick_place_teleop.py

# AG95 几何安装检查（纯 MuJoCo，不连接 GELLO、RTDE、相机或夹爪）
python teleop/view_ag95_geometry.py
```

> 无 GELLO 硬件时自动进入纯仿真模式，UR5e 锁定在 home 位。

### AG95 几何安装检查

`python teleop/view_ag95_geometry.py` 使用与 `gello_teleop.py` 相同的
UR5e home 位，打开独立的 **UR5e + AG95 + D435i** MuJoCo 查看器。它不会发送
任何真机指令；`attachment_site`（法兰参考）、左右指尖参考点和 `ag95_pinch`
都会显示坐标轴。

当前采用“几何默认安装”：`flange_T_ag95_base` 为**单位变换**，即 AG95 的
`gripper_base_link` 与法兰参考坐标系重合。终端会输出
`attachment_site_T_ag95_pinch` 与距离；当前 AG95 URDF 零关节张开姿态的几何值为
约 **184.14 mm**。这不是示教器的 TCP 设置，也不会把该值写入示教器。

等获得真实 AG95 支架的固定安装外参后，再修改
`teleop/ag95_geometry.py` 的 `DEFAULT_FLANGE_T_AG95_BASE` 并重新运行本查看器
复核；原有 2F-85 遥操场景与夹爪控制不受影响。

### 默认 AG95 仿真与 D435i 标定位姿

`gello_teleop.py`、手柄遥操、Pick&Place 遥操、规控 Pick&Place 与 Gym 环境的
默认仿真现均使用 AG95；保留原来的 0=张开、255=闭合夹爪输入，故 GELLO J6 和
手柄操作方式不变。腕部 D435i 保持旧 MuJoCo 图像坐标约定，同时通过固定
`Ry(π)` 坐标转换对齐 Park 法 `flange_T_d435i`；因此转换后的仿真 OpenCV 光学系
与实机标定光学系重合。详见 `docs/D435I_FRAME_TRACE.md`。

2F-85 没有删除。如需打开旧模型，显式加载
`scenes/scene_ur5e_2f85.xml` 或 `scenes/scene_desktop_pick_place_2f85.xml`；
这些文件保留原始 2F-85 场景内容，不是默认入口。

---

## 真实 UR5e 硬件

真机用 **`smolvla_ur5e`** 环境（`mujoco_ur5_py312` 没有 `ur_rtde` /
`dynamixel_sdk` / `pyserial`）。

### 开机前检查表

按顺序，任何一步不过就不要往下走：

1. **示教器**：机器人上电、松刹车（Initialize → Start），
   `safetymode` 显示 Normal，右上角下拉 **Local → Remote Control**。
   不切 Remote Control，RTDE 连不上控制。
2. **网线**：主机网卡与机器人同网段（机器人 `192.168.1.10`）。
   注意 `硬件清单.md` 里写的网卡名可能已过时，用 `ip -brief addr` 确认实际网卡。
3. **急停在手边。** 第一次跑真机时手放在急停上。
4. **GELLO**：插上，确认 `/dev/gello` 存在。
5. **夹爪**（可选）：插上，确认 `/dev/dh_gripper` 存在；不用就加 `--no-gripper`。

### 启动流程

```bash
conda activate smolvla_ur5e
cd /home/kaly-guo/CodeSpcae/gello_teleop

# L0：无硬件测试门禁，必须全绿
python teleop/real/run_tests.py

# L1：只读体检，零运动。检查网络、robotmode、safetymode、
#     Remote Control、GELLO 读取速率、夹爪总线、仿真↔真机关节约定
python -m teleop.real.check_hardware

# L2：全链路空跑 —— 连接、读状态、每帧过滤波器，但不发任何运动指令
python teleop/gello_teleop.py --target mirror --dry-run

# L3：真机 + 仿真预览（推荐的真机模式）
python teleop/gello_teleop.py --target mirror

# L3 + 双相机预览：腕部 D435i + 外置 RGB 在一个独立 OpenCV 窗口显示
python teleop/gello_teleop.py --target mirror --camera-preview

# L3 + 双相机 + 录制：采集 RGB-D + 状态数据到 /media/kaly-guo/gello_data/<task>/session_*/
python teleop/gello_teleop.py --target mirror \
    --record-dir /media/kaly-guo/gello_data \
    --camera-preview \
    --task pick_banana

# 如果外置相机路径不是默认的 by-id 设备，显式指定：
python teleop/gello_teleop.py --target mirror --camera-preview \
    --external-camera /dev/v4l/by-id/usb-...-video-index0

# 其他选项
python teleop/gello_teleop.py --target real          # 真机，无窗口
python teleop/gello_teleop.py --target mirror --no-gripper
python teleop/gello_teleop.py --target real --robot-ip 192.168.1.105
```

推荐 `--target mirror` 而不是 `--target real`：仿真里跑的是**滤波后实际发给
servoJ 的目标**，MuJoCo 手臂和物理手臂不一致就说明真出了问题（关节约定不
匹配、保护性停机、机器人跟不上），而不是渲染差异。

### 接入与脱离

真机**不会自动接入**。流程是：

1. 程序进入 WAITING，终端持续打印 GELLO 与机器人实测位姿的每关节偏差。
   此时真机后端**什么都不发**，手臂由控制器自己锁住。
2. 把 GELLO 摆到与机器人当前位姿一致（每个关节都要在 10° 内）。
3. 按 **SPACE**（`--target real` 无窗口，敲 **Enter**）接入。
   没对齐时按了也会被拒绝，终端会告诉你差多少。
4. 2 秒余弦斜坡从实测位姿过渡到 GELLO 位姿，然后进入全跟踪。
5. **ESC**（无窗口模式敲 `x` + Enter）随时脱离，手臂停住，可以重新摆 GELLO。

使用 `--record-dir` 时必须给出 `--task`；任务名只允许小写英文、数字和下划线，且必须
以英文开头，例如 `pick_banana`。相机和可选预览会在 WAITING 阶段就绪，但不会创建
`/media/kaly-guo/gello_data/pick_banana/session_*` 或写入数据。只有第 3 步成功接入后才会创建 session 并开始
记录；未接入、对齐被拒绝或录制初始化失败均不会留下空会话。`Ctrl+C` 结束当前示范并写入
`summary.json`。

以下情况会自动脱离并停车，终端会说明原因：

| 原因 | 处理 |
|---|---|
| GELLO 输入失效 > 0.2 s | 检查 USB 连接与总线，重新对齐后接入 |
| 输入领先机器人 > 30° | GELLO 动得太快，慢一点 |
| 某关节到软限位 | GELLO 摆超出机器人可达范围了 |
| 保护性停机 / safetymode 异常 | 示教器上清除，再重新接入 |

单帧坏包（跳变 > 15°）只会保持上一目标，不脱离 —— 掉一两个 Dynamixel 包
不该踢掉整个会话。

### 真机限幅

保守起步，全部在 `teleop/real/config.py` 里可调：

| 参数 | 值 |
|---|---|
| 关节速度 | 0.5 rad/s ≈ 29°/s |
| 关节加速度 | 2.0 rad/s² ≈ 115°/s² |
| 软限位 | 比真实限位内缩 10°（±170°） |
| TCP 下限 | base 系 z ≥ 3 cm |
| 控制频率 | 100 Hz |

调完限幅重跑 `python teleop/real/run_tests.py` 确认滤波器仍然收敛。

---

## SmolVLA 固定任务自主执行

完整的分阶段命令顺序见 [SmolVLA 自主执行操作指南](SMOLVLA_AUTONOMY_RUNBOOK.md)；本次硬件
验证数据见 [60 秒 dry-run 实验记录](EXPERIMENTS/2026-08-04-smolvla-autonomy-dry-run.md)。

`smolvla_edge_deploy/onnx/` 是本地模型部署目录（ONNX、归一化参数和配置），**不纳入
Git 提交**。代码入口只接收该目录的路径。当前任务严格固定为“香蕉 → 白纸”；执行前不要
改变香蕉、白纸、腕部相机或外置相机的位置。

模型观测通道已经固定，不能交换：`cam1` 是腕部 D435i RGB，`cam2` 是固定外置 RGB。
模型动作是 50×7 的**关节目标**（6 个弧度关节 + 夹爪闭合度），不经过 IK。每一个实际
关节目标仍会先经过 `RealBackend.step()` 和 `SafetyFilter`，不会有直接 `servoJ` 的路径。

先运行离线门禁和只读硬件检查：

```bash
conda activate smolvla_ur5e
cd /home/kaly-guo/CodeSpcae/gello_teleop

python teleop/real/run_tests.py
python -m teleop.real.check_hardware
```

然后执行 **60 秒真机传感器 dry-run**。它会打开双相机、连接 RTDE dashboard/receive 并运行
RTX 4060 推理，但不会创建 RTDE 控制接口，不会发送机械臂或夹爪命令：

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --models smolvla_edge_deploy/onnx
```

程序启动时，子进程会强制选择 `CUDAExecutionProvider`，并运行 ONNX 参考自测；没有 GPU、
CUDA/cuDNN 加载失败或自测误差超限都会在连接机器人之前退出。每一份运行记录写到
`autonomy_runs/run_*/events.jsonl`，dry-run 中的每个计划下发都标为
`"would_send": true`。控制器最多等待 10 秒让该子进程完成模型加载；在收到 `ready` 前不
连接 RTDE。此阶段按 `Ctrl+C` 仍会立即以 `operator_stop` 安全退出，不应把 ONNX 初始化中的
子进程中断误判为模型故障。

只有在一次完整 dry-run 没有 `sensor_not_ready`、`inference_timeout` 或
`backend_rejected` 后，确认以下事项才允许执行：

1. 香蕉和白纸都处于训练时的固定布局；腕部 D435i 与外置相机的位置均未变化。
2. 示教器为 Normal / Remote Control，急停可立即触及。
3. 夹爪已完成独立自检，且需要由策略控制夹爪。

实际执行必须显式给出两项开关；`--confirm-fixed-task` 是对上述固定布局的人工确认：

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --models smolvla_edge_deploy/onnx \
  --execute --confirm-fixed-task
```

在 RTDE receive 建连后，程序会最多等待 2 秒，直到取得第一对满足 100 ms 帧龄和 50 ms
时间差要求的双相机帧；在这段等待期不会 arm、启动 watchdog 或下发任何动作。之后的默认和
执行模式都会在以下任一情况立即停止并调用 `disengage()`：相机帧超过 100 ms、两相机时间差
超过 50 ms、推理结果超过 300 ms、动作块无效/过期、RTDE 安全过滤拒绝、`Ctrl+C`，或运行
达到 60 秒。`Ctrl+C` 是人工立即停止；任务成功也应在 60 秒内人工停止，而不是让机器人继续
循环。

结束后先检查审计日志，再决定是否再次执行：

```bash
rg -n 'sensor_not_ready|inference_timeout|backend_rejected|would_send' \
  autonomy_runs/*/events.jsonl
```

---

## Keyboard Controls

### PickPlaceController

| 键 | 功能 |
|---|------|
| R / Enter | 启动一个 pick-and-place 周期 |
| A | 切换自动循环模式 |
| C | 切换相机（Free / D435i / Overview） |
| D | 切换示教录制开关 |
| ESC | 退出 |

### GELLO Teleop (gello_teleop.py)

| 键 | 功能 |
|---|------|
| SPACE | 进入遥操（真机模式下未对齐会被拒绝） |
| ESC / X | 脱离遥操，手臂停住 |
| G | 切换夹爪开/关（GELLO J6 在控时无效，用扳机） |
| C | 切换 D435i 腕部相机 / 自由视角 |
| Ctrl+C | 退出 |

`--target real` 没有窗口，用终端输入：

| 输入 | 功能 |
|---|------|
| Enter | 进入遥操 |
| `x` + Enter | 脱离 |
| `q` + Enter | 退出 |

### Pick-and-Place Teleop (pick_place_teleop.py)

| 键 | 功能 |
|---|------|
| R | 随机化物体位置 |
| T | 将选中物体传送到夹爪下方 |
| 1-2 | 选择目标物体 |
| B | 切换自动抓取模式 |
| P | 打印状态 |
| H | 复位到 HOME |
| SPACE | 强制进入遥操 |
| G | 切换夹爪 |
| C | 切换相机 |

### Gamepad Teleop

| 手柄 | 功能 |
|------|------|
| 右摇杆 X/Y | EE 线速度 (工具坐标系 X/Y) |
| 方向键 上/下 | EE 线速度 Z (工具坐标系) |
| 左摇杆 X/Y | EE 角速度 (roll/pitch) |
| L2 / R2 | EE 角速度 (yaw) |
| A | 切换遥操启用/禁用 |
| B | 切换夹爪开/关 |
| C | 切换 D435i 相机/自由视角 |
| Ctrl+C | 退出 |

---

## 鼠标操作（MuJoCo Viewer）

| 操作 | 效果 |
|------|------|
| 右键拖动 | 旋转视角 |
| 中键拖动 | 平移视角 |
| 滚轮 | 缩放 |
| 双击模型 | 跟踪该物体（镜头跟随） |
| Ctrl+右键拖动 | 以选中物体为中心旋转 |
| 左键双击地面 | 取消跟踪，恢复自由视角 |

---

## MuJoCo 原生快捷键

| 快捷键 | 功能 |
|--------|------|
| Tab | 切换右侧 UI 面板 开/关 |
| F1 | 显示/隐藏 帮助文本 |
| F2 | 切换 线框/实体 渲染 |
| Space | 暂停/继续 物理模拟 |
| Backspace | 重置模拟 |
| . | 单步模拟（暂停时） |
| [ / ] | 减慢/加快 模拟速度 |
| ; | 切换 透视/正交 投影 |

---

## MuJoCo UI 面板

启动后右侧可折叠面板（Tab 切换）：

| 面板 | 内容 |
|------|------|
| Info | FPS、仿真时间、内存占用 |
| Solver | 约束求解器迭代数、残差 |
| Actuator | 各关节力矩、控制信号 |
| Joint | 各关节位置、速度 |

---

## 技术参考

所有技术参数（关节定义、坐标系、re-parenting 参数、硬件配置、场景布局常量）详见 `TECHNICAL_REFERENCE.md`。
