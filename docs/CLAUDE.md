# GELLO Teleop — Project Codegraph

GELLO 物理臂 → MuJoCo UR5e 遥操系统 + Pick-and-Place 仿真平台，
可切换到真实 UR5e 硬件（`--target sim|real|mirror`）。

运行环境：

| 用途 | 环境 | 说明 |
|---|---|---|
| 纯仿真 | `mujoco_ur5_py312` | 只有 mujoco |
| GELLO 或真机 | **`smolvla_ur5e`** | mujoco + dynamixel_sdk + pyserial + ur_rtde |

任何涉及硬件的命令（GELLO、UR5e、DH 夹爪）都用 `smolvla_ur5e`。

## 文件结构

```
gello_teleop/
├── scenes/
│   ├── scene_desktop_pick_place.xml    # 桌面 pick-place 场景（桌+箱+物体）
│   └── scene_ur5e_gripper.xml          # 基础 UR5e 场景（不含物体）
├── models/
│   ├── gripper_2f85.xml                # Robotiq 2F-85 夹爪模型
│   └── realsense_d435i.xml             # D435i 相机模型
├── teleop/
│   ├── gello_driver.py                 # Dynamixel 硬件驱动（/dev/gello）
│   ├── gello_teleop.py                 # 遥操主程序（--target sim|real|mirror）
│   ├── pick_place_teleop.py            # Pick-and-place 遥操（仅仿真）
│   ├── gamepad_teleop.py              # 手柄遥操（无 GELLO 替代）
│   └── real/                           # 真实硬件层
│       ├── config.py                   # 真机常量（IP、限幅、夹爪寄存器）
│       ├── safety.py                   # SafetyFilter —— 通往 servoJ 的唯一路径
│       ├── ur5e_rtde.py                # UR5e RTDE 封装（连接门禁、moveJ home）
│       ├── dh_gripper.py               # DH AG-100 Modbus-RTU 驱动
│       ├── backends.py                 # Sim / Real / Mirror 后端
│       ├── check_hardware.py           # 只读体检（零运动）
│       ├── run_tests.py                # L0 门禁：跑下面全部测试
│       ├── test_backends.py            # RealBackend 端到端
│       ├── test_engagement.py          # 接入状态机
│       └── test_sim_regression.py      # 仿真行为逐位未变
├── planning/
│   ├── pick_place_controller.py        # 状态机 pick-and-place 控制器
│   └── pick_place_env.py              # Gymnasium RL 环境（为 BC→PPO 准备）
├── docs/
│   ├── CLAUDE.md                       # 本文件 —— 项目地图
│   ├── TECHNICAL_REFERENCE.md          # 单点真相源（所有技术参数）
│   ├── OPERATION.md                    # 操作指南
│   ├── TROUBLESHOOTING.md              # 问题记录
│   ├── HANDOVER.md                     # 交接文档
│   └── README.md                       # 项目简介
├── assets/ -> symlink (UR5e + Robotiq 网格)
├── objects/ -> symlink (物体 STL 网格)
├── demos/                              # 示教录制数据
├── .agents/
│   └── gello-teleop.md                 # 遥操系统 agent
└── graphify-out/                       # 知识图谱输出
```

## 核心架构

```
                  ┌─────────────┐
                  │ scene XMLs  │
                  └──────┬──────┘
                         │ MjModel.from_xml_path()
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
   ┌──────────┐  ┌────────────┐  ┌──────────┐
   │ teleop/  │  │ planning/  │  │ planning/│
   │ gello_*  │  │controller │  │ env.py   │
   │ gamepad  │  │ (状态机)   │  │(RL接口)  │
   └──────────┘  └────────────┘  └──────────┘
          │              │              │
          └──────────────┴──────────────┘
                     │
                     ▼
              ┌──────────────┐
              │ MuJoCo 仿真  │
              │ (mj_step 60Hz)│
              └──────────────┘
```

## 数据流

```
GELLO 物理臂 ──[Dynamixel SDK]──▶ teleop/gello_driver.py
                                        │
                                        ▼
                                teleop/gello_teleop.py    ← 关节映射 + 三段式接入
                                        │  （唯一的遥操循环，不知道目标是谁）
                                        ▼
                                  TeleopBackend
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                     ▼
        SimBackend            RealBackend           MirrorBackend
              │                     │                     │
     data.ctrl[actuator]     SafetyFilter          两者都走
              │                     │              （仿真跑的是
              ▼                     ▼               滤波后的目标）
       MuJoCo mj_step()      servoJ @ 100Hz
              │              + DH AG-100 夹爪
              ▼                     │
       渲染 + 60Hz 循环             ▼
                              真实 UR5e
```

`--target real|mirror` 时每个目标都必须过 `SafetyFilter`，没有第二条路径。
`pick_place_teleop.py` 未接入 backend，仍是纯仿真。

## PickPlaceController 状态机

```
IDLE → APPROACH → DESCEND → GRASP → LIFT → TRANSPORT → RELEASE → DONE → IDLE...
```

详细参数、坐标系、re-parenting 等所有技术常量见 `TECHNICAL_REFERENCE.md`。
操作指南见 `OPERATION.md`。

## Python 依赖树

```
pick_place_controller.py    ← standalone, 只依赖 scenes/
pick_place_env.py           ← standalone, 只依赖 scenes/
pick_place_teleop.py        ← 依赖 gello_driver (可选)
gello_teleop.py             ← 依赖 gello_driver (可选) + real/backends
gamepad_teleop.py           ← standalone, 只依赖 scenes/

real/backends.py            ← real/safety, real/config
                              real/ur5e_rtde、real/dh_gripper 都是延迟导入
real/safety.py              ← real/config （纯 numpy，无硬件依赖）
real/ur5e_rtde.py           ← ur_rtde（延迟）
real/dh_gripper.py          ← pyserial（延迟）
```

`real/` 里的重量级依赖全部延迟导入：没装 `ur_rtde` / `pyserial` 的机器上
`--target sim` 照常工作。
