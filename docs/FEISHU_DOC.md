# GELLO → UR5e MuJoCo 遥操作完整操作手册

> 本文档覆盖 GELLO 物理臂遥操 UR5e 机械臂的全流程操作说明，包括硬件连接、验证标定、遥操作启动、数据采集及相机标定。

---

## 0. 系统概述与环境准备

### 0.1 项目简介

本项目使用 GELLO 物理臂作为主端（leader），通过 Dynamixel 电机读取关节角度，驱动 MuJoCo 仿真或真实 UR5e 机械臂（follower）完成遥操作。系统支持三种目标模式：

| 模式 | `--target` | 说明 |
|------|-----------|------|
| 纯仿真 | `sim` | 仅 MuJoCo 仿真，无需真实硬件 |
| 真机 | `real` | 仅控制真实 UR5e，无渲染窗口 |
| 镜像 | `mirror` | 真机 + MuJoCo 预览窗口（**推荐真机模式**） |

### 0.2 硬件清单

| 组件 | 型号/规格 | 用途 |
|------|----------|------|
| GELLO 主端臂 | Dynamixel XL330/XC330 ×7 | 关节角度输入（6轴 + 夹爪扳机） |
| U2D2 适配器 | FTDI FT232R | USB 转 Dynamixel TTL |
| UR5e 机械臂 | Universal Robots UR5e | 从端执行 |
| DH AG-100 夹爪 | 大华 AG-100 | 末端抓取（Modbus-RTU） |
| D435i 相机 | Intel RealSense D435i | 腕部 RGB-D 感知 |
| 外置相机 | LRCP P1080P USB | 固定视角 RGB |
| 网卡 | enp8s0 | 与 UR5e 通信（192.168.1.x） |

### 0.3 Conda 环境

| 用途 | 环境名 | 关键依赖 |
|------|--------|----------|
| GELLO / 真机 | **`smolvla_ur5e`** | mujoco + dynamixel_sdk + pyserial + ur_rtde |
| 纯仿真 | `mujoco_ur5_py312` | 仅 mujoco |

> **任何涉及硬件的操作都使用 `smolvla_ur5e`**。`mujoco_ur5_py312` 只能跑纯仿真。

### 0.4 udev 串口别名（必须配置）

GELLO 适配器和 DH 夹爪都是 FTDI FT232R 芯片，`/dev/ttyUSB*` 编号随插入顺序变化。必须通过 udev 规则绑定别名：

- **`/dev/gello`** → GELLO 适配器（FTDI SN: A50285BI）
- **`/dev/dh_gripper`** → DH 夹爪（FTDI SN: AQ0296VJ）

规则文件：`/etc/udev/rules.d/99-robot-serial.rules`

```bash
# 验证别名存在
ls -l /dev/gello /dev/dh_gripper
```

### 0.5 目录结构

```
gello_teleop/
├── teleop/
│   ├── gello_driver.py          # Dynamixel 硬件驱动
│   ├── gello_teleop.py          # 遥操主程序
│   ├── gamepad_teleop.py        # 手柄遥操
│   ├── pick_place_teleop.py     # Pick-place 遥操
│   └── real/
│       ├── config.py            # 真机常量（IP、限幅、寄存器）
│       ├── safety.py            # SafetyFilter 七级流水线
│       ├── ur5e_rtde.py         # UR5e RTDE 封装
│       ├── dh_gripper.py        # DH AG-100 驱动
│       ├── backends.py          # Sim/Real/Mirror 后端
│       ├── check_hardware.py    # 只读硬件体检
│       └── run_tests.py         # L0 测试门禁
├── data_collection/
│   ├── recorder.py              # 非阻塞原始数据录制
│   ├── realsense_d435i.py       # D435i 流
│   ├── external_camera.py       # 外置相机流
│   ├── convert_to_lerobot.py    # → LeRobot v3.0 转换
│   └── live_preview.py          # 双相机预览
├── calibration/
│   ├── robot_camera_handeye.py  # 手眼标定
│   └── charuco_stereo.py        # 双相机立体标定
└── scenes/
    ├── scene_ur5e_gripper.xml   # 基础 UR5e 场景
    └── scene_desktop_pick_place.xml  # 桌面 Pick-Place 场景
```

---

## 1. GELLO 连接与验证标定

### 1.1 硬件连接

1. 用 USB 线连接 U2D2 适配器到主机
2. 将 GELLO 的 7 个 Dynamixel 电机通过 TTL 总线串联到 U2D2
3. 电机 ID 1-6 对应 UR5e 关节 J0-J5，ID 7 为夹爪扳机

### 1.2 Dynamixel 电机配置

**波特率修改（首次使用必须）：**

使用 Dynamixel Wizard 软件将每个电机波特率改为 **1 Mbps (1000000 bps)**，协议设为 **Protocol 2.0**。

电机参数：

| 参数 | 值 |
|------|-----|
| 电机型号 | XL330-M288-T / XC330-M181-T |
| 电机 ID | [1, 2, 3, 4, 5, 6, 7] |
| 波特率 | 1,000,000 bps |
| 协议 | Dynamixel Protocol 2.0 |
| 分辨率 | 4096 tick/rev |
| 控制模式 | 4 (Extended Position，多圈，无力矩) |

### 1.3 电机扫描与连接测试

```bash
conda activate smolvla_ur5e
cd ~/CodeSpcae/gello_teleop

# 扫描电机总线，读取实时角度
python teleop/gello_driver.py
```

预期输出：7 个电机 ID 全部被扫描到，持续打印各关节角度（度）：

```
[GELLO] Connected: /dev/gello @ 1000000 bps
[GELLO] Found motors: [1, 2, 3, 4, 5, 6, 7]
[GELLO] Ready!
[GELLO] Reading joint angles (Ctrl+C to stop)...
  Joints (deg):    88.7   170.9   -89.1  -177.5    89.3    90.4    15.2
```

如果某个 ID 缺失，用 Wizard 检查该电机的 ID 和波特率设置。

### 1.4 GELLO 零位标定

GELLO 没有力矩，启动时处于塌缩姿态。需要标定 GELLO 零位与 UR5e HOME 位的对应关系。

**UR5E_HOME 位姿（不可修改）：**

```
J0: -90°  J1: -90°  J2: -90°  J3: -90°  J4: +90°  J5: 0°
```

即 `[-π/2, -π/2, -π/2, -π/2, π/2, 0]` rad。

**标定步骤：**

1. 手动将 GELLO 摆到与 UR5E_HOME 一致的姿态
2. 运行 `python teleop/gello_driver.py` 读取六关节角度
3. 计算 JOINT_OFFSETS：`offset = UR5E_HOME_target - GELLO_reading`
4. 取整到 π/2 的倍数
5. 将结果写入 `teleop/gello_teleop.py` 的 `JOINT_OFFSETS` 数组

**当前标定值（2026-07-27，更换舵机后二次调整）：**

| 关节 | UR5e 目标 | GELLO 读数 | offset |
|------|----------|-----------|--------|
| J0 | -90° | ~88.7° | -180° (-π) |
| J1 | -90° | ~170.9° | -270° (-3π/2) |
| J2 | -90° | ~-89.1° | 0° |
| J3 | -90° | ~-177.5° | +90° (+π/2) |
| J4 | +90° | ~89.3° | +180° (+π) |
| J5 | 0° | ~90.4° | -90° (-π/2) |

关节方向修正：`JOINT_DIRECTIONS = [1, 1, -1, 1, 1, 1, 1]`（J2 方向为 -1，J4 已修正）。

映射公式：

```
UR5e_target = GELLO_angle × JOINT_DIRECTIONS[i] × JOINT_SCALES[i] + JOINT_OFFSETS[i]
```

### 1.5 夹爪 J6 标定

GELLO 第 7 个电机（ID 7）用作夹爪扳机，线性映射到 Robotiq 2F-85 控制值（0=全开，255=全闭）：

```python
GRIPPER_J6_OPEN_DEG = 27.9       # J6 角度，夹爪全开
GRIPPER_J6_CLOSED_DEG = -34.9    # J6 角度，夹爪全闭

ctrl = clamp((27.9 - j6_deg) / 62.8 × 255, 0, 255)
```

如果更换夹爪或舵机后映射不准：扳机全开时记录 J6 角度 → 更新 `GRIPPER_J6_OPEN_DEG`；全闭时记录 → 更新 `GRIPPER_J6_CLOSED_DEG`。

### 1.6 GELLO 读取性能

**实测数据（2026-07-27）：**

- GroupSyncRead 耗时：19.0ms（中位值），范围 [18.8, 19.2]ms
- 最大读取速率：~52.6 Hz（受 FT232R `latency_timer=16ms` 限制）
- 因此控制频率设为 **50 Hz**

如果要提升到 100 Hz，降低 FTDI 延迟：

```bash
# 临时生效
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB1/latency_timer

# 持久化（写入 udev 规则）
ATTR{device/latency_timer}="1"
```

---

## 2. GELLO 遥操作启动说明

### 2.1 开机前检查表（真机模式）

按顺序逐项确认，任何一步不过就不要往下走：

| # | 检查项 | 操作 |
|---|--------|------|
| 1 | **示教器** | 机器人上电 → 松刹车（Initialize → Start），`safetymode` 显示 Normal |
| 2 | **Remote Control** | 示教器右上角下拉 **Local → Remote Control**（不切 RTDE 连不上） |
| 3 | **网线** | 主机与机器人同网段（默认 `192.168.1.10`），用 `ip -brief addr` 确认网卡 |
| 4 | **急停** | 急停在手边。第一次跑真机时手放在急停上 |
| 5 | **GELLO** | USB 插入，确认 `/dev/gello` 存在 |
| 6 | **夹爪（可选）** | USB 插入，确认 `/dev/dh_gripper` 存在；不用则加 `--no-gripper` |

### 2.2 L0 门禁测试

任何真机会话之前必须运行，**必须全绿通过**：

```bash
conda activate smolvla_ur5e
cd ~/CodeSpcae/gello_teleop

python teleop/real/run_tests.py
```

覆盖：SafetyFilter 43 项 selftest、夹爪离线 16 项、RealBackend 端到端 10 组、接入状态机 5 组、仿真回归测试。用错解释器会以 exit 2 退出。

### 2.3 L1 硬件体检（只读，零运动）

```bash
python -m teleop.real.check_hardware
```

检查 7 组：

| 组 | 内容 | 预期结果 |
|----|------|----------|
| [1] Python 环境 | 7 个库是否就位 | 全绿 |
| [2] 网络 | 网卡 IP、ping、端口 | enp8s0 192.168.1.100/24，ping < 1ms，29999/30004 开放 |
| [3] 机器人状态 | sn、固件、模式 | RUNNING / NORMAL |
| [4] 关节约定 | 仿真 vs 实测 TCP | 横向误差 < 2cm（详见 §2.12） |
| [5] GELLO | 电机扫描与读取 | 7 个 ID 全应答，~53 Hz |
| [6] 夹爪 | Modbus 寄存器 | 已初始化，位置读正常 |
| [7] D435i | USB 枚举 | (SKIP 不阻塞遥操) |

**唯一阻塞项：** 示教器未切 Remote Control。D435i 的 SKIP 不影响遥操作，只影响录制。

### 2.4 L2 全链路空跑

连接、读状态、每帧过滤波器，但**不发任何运动指令**：

```bash
python teleop/gello_teleop.py --target mirror --dry-run
```

确认所有连接正常、数据流畅通后再进入 L3。

### 2.5 仿真模式启动（无需硬件）

```bash
conda activate mujoco_ur5_py312   # 或 smolvla_ur5e
cd ~/CodeSpcae/gello_teleop

python teleop/gello_teleop.py
```

无 GELLO 硬件时自动进入纯仿真模式，UR5e 锁定在 home 位。GELLO 插入后会自动检测：将 GELLO 摆到 home 附近（各关节偏差 < 17°），仿真臂自动接入跟随。

### 2.6 真机模式启动

```bash
conda activate smolvla_ur5e
cd ~/CodeSpcae/gello_teleop

# L3：真机 + 仿真预览（推荐）
python teleop/gello_teleop.py --target mirror

# 仅真机（无窗口，通过终端控制）
python teleop/gello_teleop.py --target real

# 不用夹爪
python teleop/gello_teleop.py --target mirror --no-gripper

# 指定机器人 IP
python teleop/gello_teleop.py --target real --robot-ip 192.168.1.105
```

> **推荐使用 `--target mirror`**：仿真里跑的是滤波后实际发给 servoJ 的目标，MuJoCo 手臂和物理手臂不一致就说明真出了问题（关节约定不匹配、保护性停机、机器人跟不上），而不是渲染差异。

### 2.7 三段式接入流程

真机**不会自动接入**。流程分三个阶段：

**Phase 0: WAITING（等待对齐）**

- 程序持续打印 GELLO 与机器人实测位姿的每关节偏差
- 此时真机后端**什么都不发**，手臂由控制器自己锁住
- 把 GELLO 摆到与机器人当前位姿一致（每个关节都要在 **10°** 内）

**Phase 1: RAMPING（斜坡过渡）**

- 按 **SPACE**（无窗口模式敲 **Enter**）接入
- 没对齐时按了也会被拒绝，终端会显示偏差
- 2 秒余弦斜坡从实测位姿过渡到 GELLO 位姿

**Phase 2: TELEOP（全跟踪）**

- GELLO 动作实时映射到 UR5e
- 按 **ESC**（无窗口模式敲 `x` + Enter）随时脱离，手臂停住

**仿真 vs 真机接入参数对比：**

| 参数 | 仿真 | 真机 |
|------|------|------|
| 对齐阈值 | 0.30 rad (17°) | REAL_ENGAGE_THRESHOLD = 10° |
| 斜坡时间 | 1.0 s | REAL_ENGAGE_RAMP_TIME = 2.0 s |
| 自动接入 | 是 | **否**（必须手动按 SPACE） |
| 对齐基准 | UR5E_HOME | 机器人 getActualQ() 实测位姿 |

### 2.8 键盘控制

**GELLO Teleop（gello_teleop.py，有窗口模式）：**

| 键 | 功能 |
|---|------|
| SPACE | 进入遥操（未对齐会被拒绝） |
| ESC / X | 脱离遥操，手臂停住 |
| G | 切换夹爪开/关（GELLO J6 在控时无效） |
| C | 切换 D435i 腕部相机 / 自由视角 |
| Ctrl+C | 退出 |

**无窗口模式（`--target real`）：**

| 终端输入 | 功能 |
|----------|------|
| Enter | 进入遥操 |
| `x` + Enter | 脱离 |
| `q` + Enter | 退出 |

### 2.9 自动脱离条件

以下情况会自动脱离并停车，终端会说明原因：

| 原因 | 阈值 | 处理 |
|------|------|------|
| GELLO 输入失效 | > 0.2 s | 检查 USB 连接，重新对齐后接入 |
| 输入领先机器人 | > 30° | GELLO 动得太快，慢一点 |
| 某关节到软限位 | ±170° | GELLO 超出机器人可达范围 |
| 保护性停机 / safetymode 异常 | — | 示教器清除后重新接入 |

> 单帧坏包（跳变 > 15°）只会保持上一目标，不脱离。

### 2.10 安全限幅

全部在 `teleop/real/config.py` 中可调。保守起步：

| 参数 | 值 | 说明 |
|------|-----|------|
| 关节速度 | 0.5 rad/s ≈ 29°/s | 单关节最大 |
| 关节加速度 | 2.0 rad/s² | 单关节最大 |
| 软限位 | ±170° | 比真实限位内缩 10° |
| TCP 下限 | base 系 z ≥ 3 cm | 防撞桌面 |
| 控制频率 | 50 Hz | 受 GELLO 读取速度限制 |

### 2.11 SafetyFilter 七级流水线

每个伺服目标必须经过 `teleop/real/safety.py` 的七级检查，**没有旁路**：

| 级 | 检查 | 越限动作 |
|---|------|----------|
| 1 | NaN / None / 形状错 | 保持上一目标 |
| 2 | 输入单帧跳变 > 预算 | 保持上一目标 |
| 2b | 输入领先机器人 > 30° | **请求脱离** |
| 3 | 输入失效 > 0.2s | **请求脱离** |
| 4 | 速度 > 0.5 rad/s | 限幅 |
| 5 | 加速度 > 2.0 rad/s² | 限幅 |
| 6 | 超出软限位 | 裁剪到限位内 |
| 7 | 预测 TCP 低于桌面 | 否决，保持上一目标 |

### 2.12 仿真 ↔ 真机关节约定

**实测结论（2026-07-27）：MuJoCo menagerie 的 UR5e 关节零点与符号，与真实控制器 `getActualQ()` 完全一致。不需要任何 `SIM_TO_REAL_SIGN` / `SIM_TO_REAL_OFFSET`。**

实测 `q = [-90.68, -89.41, -90.50, -90.11, 90.00, -0.04]°` 时：

| 量 | x | y | z |
|----|---|---|---|
| MuJoCo 法兰 | -0.1398 | -0.4859 | +0.4886 |
| RTDE getActualTCPPose() | -0.1417 | -0.4867 | +0.2026 |

横向（xy）误差 0.21 cm，z 方向 28.6 cm 残差全在工具轴方向——这是示教器上配的 TCP 工具偏移（实测 286.0 mm），不是关节不匹配。

> **必须注意 base vs base_link 坐标系的坑：** menagerie 的 `base` body = URDF 的 `base` 系（带 180° Z 旋转），RTDE 报的是 `base_link` 系。两者差绕 Z 的 180°。只取 z 时没有影响，取 x/y 时必须补上这个旋转，否则结果偏 ~105 cm。

### 2.13 DH AG-100 夹爪

| 参数 | 值 |
|------|-----|
| 协议 | Modbus-RTU, 115200 bps, slave 1 |
| 位置范围 | 0（全闭）~ 1000（全开） |
| 力范围 | 20-100（默认 30%） |
| 速度范围 | 1-100（默认 50%） |

**关键寄存器：**

| 寄存器 | 地址 | 功能 |
|--------|------|------|
| INITIALIZE | 0x0100 | 写 1 触发标定行程（手指会动！） |
| FORCE | 0x0101 | 20-100 (%) |
| POSITION | 0x0103 | 0-1000 |
| SPEED | 0x0104 | 1-100 (%) |
| INIT_STATUS | 0x0200 | 1=已标定 |
| GRIP_STATUS | 0x0201 | 0 运动中 / 1 到位 / 2 夹住 / 3 掉落 |
| POSITION_FB | 0x0202 | 0-1000 |

**方向转换（只在一处做）：**

| | 开 | 闭 |
|---|---|---|
| Robotiq 2F-85（仿真 ctrl） | 0 | 255 |
| DH AG-100（真机 position） | 1000 | 0 |

### 2.14 RTDE Watchdog 注意事项

关键设计决策（2026-07-27 实测定位）：

1. **`setWatchdog` 不在 `connect()` 时注册**——它在 `arm_watchdog()` 中由 `start_loop()` 调用，在循环第一次迭代前。因为 GELLO 初始化（scan_bus + torque_disable）耗时 ~387ms，超过了 100ms 容错窗口。
2. **WAITING 阶段 `RealBackend.hold()` 每帧 `keep_alive()`**——踢狗不携带目标，保活但不移动。
3. **`servo_joints` 捕获返回值并计数**——状态行显示 `servo=` / `REJECTED=` / `kick=`。

### 2.15 手柄遥操（无 GELLO 替代方案）

```bash
conda activate mujoco_ur5_py312
python teleop/gamepad_teleop.py
```

| 手柄 | 功能 |
|------|------|
| 右摇杆 X/Y | EE 线速度 (X/Y) |
| 方向键 上/下 | EE 线速度 Z |
| 左摇杆 X/Y | EE 角速度 (roll/pitch) |
| L2 / R2 | EE 角速度 (yaw) |
| A | 切换遥操 |
| B | 切换夹爪 |

---

## 3. 数据采集说明

### 3.1 采集架构

真机遥操数据采集的目标：将腕部 D435i、固定外置 RGB 相机、DH AG-100 夹爪、UR5e 状态和 GELLO 输入在同一主机时钟下完整连通。

最终训练格式为 **LeRobot v3.0**；本目录保留无损 staging 格式以便审计，随后转换。

采集只读传感器，**不新增任何 UR5e 或夹爪运动指令**。

### 3.2 软件依赖

```bash
conda activate smolvla_ur5e
pip install -r data_collection/requirements-hardware.txt

# LeRobot 会安装 opencv-python-headless（无 GUI），为预览窗口覆盖安装：
python -m pip install --force-reinstall --no-deps opencv-contrib-python==4.13.0.92

# 验证 GUI 后端
python -c "import cv2; print(cv2.__version__, cv2.currentUIFramework())"
```

### 3.3 启动采集

```bash
conda activate smolvla_ur5e
cd ~/CodeSpcae/gello_teleop

# 真机遥操 + 录制
python teleop/gello_teleop.py --target mirror --record-dir data

# 加双相机实时预览
python teleop/gello_teleop.py --target mirror --record-dir data --camera-preview

# 指定外置相机设备
python teleop/gello_teleop.py --target mirror --record-dir data \
  --external-camera /dev/v4l/by-id/usb-LRCP_P1080P_LRCP_P1080P_200901010001-video-index0
```

> `--record-dir` 必须搭配 `--target real` 或 `--target mirror`。若 D435i/`pyrealsense2` 未就绪，程序会明确失败，不产生"看似完整、实际缺相机"的示教。

### 3.4 数据格式

每次运行创建 `data/session_YYYYmmdd_HHMMSS/`：

```
session.json             # 采集元数据、格式版本、相机内参与深度尺度
camera_calibration.json  # D435i 标定（深度尺度等）
external_camera.json     # 外置相机元数据
events.jsonl             # 一行一个事件（控制 tick / 相机帧）
rgb/00000000.npy         # 腕部 RGB uint8，H×W×3，无损
depth/00000000.npy       # 腕部深度 uint16，米值 = raw × depth_scale_m
external_rgb/00000000.npy # 外置相机 RGB uint8，H×W×3
summary.json             # 实际保存数与丢弃数
```

**控制 tick 记录内容：**
- GELLO 7 轴原始角度
- 映射后的请求关节角
- 夹爪 ctrl 值
- 实时 UR5e 实测关节位置/速度/TCP 位姿
- DH 夹爪位置和夹持状态
- 遥操阶段（waiting/ramping/teleop）
- 最近的相机帧 ID

**相机帧记录内容：**
- 设备时间戳
- 主机时间戳
- RGB 图像路径
- 深度图像路径（仅腕部）
- D435i 加速度计/陀螺仪数据（如可用）

### 3.5 性能设计

- 相机与写盘在后台线程运行
- 队列满时丢弃相机帧或记录计数，**绝不阻塞 50 Hz 控制环**
- 收尾时检查 `summary.json` 的 dropped 计数

### 3.6 转换为 LeRobot v3.0

```bash
python data_collection/convert_to_lerobot.py data/session_YYYYmmdd_HHMMSS \
  --repo-id local/gello_ur5e \
  --root datasets/gello_ur5e \
  --task "pick object"
```

输出特征：
- `observation.state` — 实测 UR5e 6 轴 + 夹爪位置
- `action` — 6 轴目标 + 夹爪命令
- `observation.images.wrist_rgb` — 腕部 RGB
- `observation.images.wrist_depth` — 腕部深度（uint16 mm）
- `observation.images.external_rgb` — 外置 RGB

转换以控制 tick 为动作主时钟，按最近邻绑定相机帧。

### 3.7 当前状态

- ✅ `SessionRecorder` — 无损 JSONL+NPY 录制
- ✅ `HardwareStateSampler` — 后台 20Hz RTDE + 5Hz Modbus 采样
- ✅ `D435iStream` — 腕部 RGB-D 流（后台线程）
- ✅ `ExternalCameraStream` — 外置 UVC 流（后台线程）
- ✅ `DualCameraPreview` — 双相机实时预览窗口
- ✅ `convert_to_lerobot.py` — → LeRobot v3.0
- ⬜ 双相机时间同步对齐策略（待实测确定容差）
- ⬜ 多段 session 自动分割
- ⬜ 采集质量实时评分

---

## 4. 标定说明

### 4.1 标定体系概述

本项目的标定不是普通立体标定。腕部 D435i 随 UR5e 运动，外置相机固定，二者相对外参会随姿态变化。因此采用**两次独立手眼标定**：

```
标定 A（腕部相机手眼）:  Charuco 板固定在台面，机器人动
  输出: T_tcp_from_d435i

标定 B（外置相机手眼）:  Charuco 板固定在 TCP，机器人动
  输出: T_base_from_external
```

### 4.2 准备 Charuco 板

打印 OpenCV Charuco 标定板（默认 7×5 方格，30mm 方格，22mm 标记，DICT_4X4_50）。

可自定义参数：

```bash
--squares-x 7 --squares-y 5 --square-mm 30.0 --marker-mm 22.0
```

### 4.3 标定 A：腕部相机手眼（wrist mode）

**前提：** 已完成 [§2.3 L1 硬件体检]，UR5e 网络连通。

**设置：** Charuco 板**固定在工作区**不动；遥操作使 D435i 从至少 **15 个**、旋转跨度超过 **20°** 的位姿观察它。

```bash
conda activate smolvla_ur5e
cd ~/CodeSpcae/gello_teleop

python calibration/robot_camera_handeye.py wrist \
  --output calibration/wrist_handeye.json
```

**操作流程：**
1. 把 Charuco 板固定在工作区内
2. 手动移动机械臂（通过遥操作或示教器），使腕部 D435i 清晰看到 Charuco 板
3. 机械臂**完全静止**后，按 **SPACE** 记录一组"图像 + RTDE TCP 位姿"
4. 重复第 2-3 步，至少 15 次，覆盖不同角度和距离
5. 按 **ENTER** 求解 → 输出 JSON
6. ESC 丢弃当前结果

### 4.4 标定 B：外置相机手眼（external mode）

**设置：** 将 Charuco 板**刚性固定在 TCP 上**；移动机械臂使外置相机从至少 15 个多样姿态观察它。

```bash
python calibration/robot_camera_handeye.py external \
  --output calibration/external_handeye.json
```

**操作流程与 wrist mode 相同**，只是板子在 TCP 上、相机在地上。

> 外置模式首次运行时没有相机内参：先用 provisional pinhole 模型收集图像，求解时自动 `calibrateCamera` 拟合内外参。

### 4.5 标定结果

每份 JSON 包含五种算法的结果：

| 算法 | OpenCV 方法 |
|------|-----------|
| Tsai | `CALIB_HAND_EYE_TSAI` |
| Park | `CALIB_HAND_EYE_PARK` |
| Horaud | `CALIB_HAND_EYE_HORAUD` |
| Andreff | `CALIB_HAND_EYE_ANDREFF` |
| Daniilidis | `CALIB_HAND_EYE_DANIILIDIS` |

以及方法间平移差异（spread_mm）和姿态多样性指标。

**优先使用 `park`**。若五种结果相差超过 ~5 mm，应补拍更分散的位姿或排查板子是否松动。

### 4.6 Charuco 双相机立体标定

标定腕部 D435i ↔ 外置相机的相对位姿（`R_external_from_wrist`, `t_external_from_wrist`）：

```bash
python calibration/charuco_stereo.py --output calibration/wrist_to_external.yml
```

**操作流程：**
1. 打印 Charuco 板，确保两个相机同时可见
2. 在不同位置/角度手持板子，按 **SPACE** 采集 20-40 对
3. 按 **ENTER** 求解 → 输出 YAML
4. ESC 取消

### 4.7 当前状态

- ✅ `robot_camera_handeye.py` — 腕部/外置手眼标定（五种算法 + 质量评估）
- ✅ `charuco_stereo.py` — D435i ↔ 外置双目立体标定
- ⬜ 标定结果自动加载到遥操管线
- ⬜ 在线重投影误差可视化
- ⬜ 多组标定结果融合

---

## 5. 故障排查

### 5.1 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| `Failed to open port` | 串口权限不足 | `sudo usermod -aG dialout $USER && newgrp dialout` |
| 电机不响应 | 外部电源、波特率或 ID | 用 Wizard 检查每个电机的波特率（必须 1Mbps）和 ID |
| 关节方向反了 | JOINT_DIRECTIONS 错误 | 对照 `TECHNICAL_REFERENCE.md §2` 修正 `gello_driver.py` |
| MuJoCo 窗口不显示 | DISPLAY 未设 | `export DISPLAY=:0` 或确认 X11 转发 |
| 真机不动（servo=0, REJECTED>0） | Watchdog 饥饿导致脚本关停 | 见 §2.14，检查 `isProgramRunning` |
| 上电后 servoJ 全被拒 | 示教器未切 Remote Control | 示教器右上角 Local → Remote |
| ttyUSB 编号混乱 | 两个 FTDI 设备抢号 | 用 `/dev/gello` 和 `/dev/dh_gripper` 别名，不用 `/dev/ttyUSB*` |

### 5.2 诊断命令速查

```bash
# GELLO 电机扫描
python teleop/gello_driver.py

# L0 测试门禁
python teleop/real/run_tests.py

# L1 硬件体检（零运动）
python -m teleop.real.check_hardware

# 仿真回归测试
python teleop/real/test_sim_regression.py

# 夹爪自检
python -m teleop.real.dh_gripper --selftest
```

---

## 6. 快速参考

### 启动真机遥操（完整流程）

```bash
# 1. 激活环境
conda activate smolvla_ur5e
cd ~/CodeSpcae/gello_teleop

# 2. L0 门禁
python teleop/real/run_tests.py

# 3. L1 体检
python -m teleop.real.check_hardware

# 4. L2 空跑
python teleop/gello_teleop.py --target mirror --dry-run

# 5. L3 真机遥操
python teleop/gello_teleop.py --target mirror
```

### 启动真机遥操 + 数据采集

```bash
python teleop/gello_teleop.py --target mirror --record-dir data --camera-preview
```

### 采集后转换数据

```bash
python data_collection/convert_to_lerobot.py data/session_YYYYmmdd_HHMMSS \
  --repo-id local/gello_ur5e --root datasets/gello_ur5e --task "pick object"
```
