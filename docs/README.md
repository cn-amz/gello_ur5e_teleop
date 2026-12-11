# GELLO → UR5e MuJoCo Teleoperation + Pick-and-Place

使用 GELLO 物理臂遥操 MuJoCo 仿真中的 UR5e 机械臂，以及传统规控 Pick-and-Place 控制器。

## 快速开始

### 传统规控（无需硬件）

```bash
cd /home/kaly-guo/CodeSpcae/gello_teleop
conda activate mujoco_ur5_py312

# 交互模式 — 按 R 启动一个 pick-and-place 周期
python planning/pick_place_controller.py

# 自动循环 + 录制示教数据
python planning/pick_place_controller.py --auto --record
```

### GELLO 遥操（需要硬件）

```bash
conda activate smolvla_ur5e           # 安装 dynamixel_sdk 的环境
python teleop/gello_teleop.py
```

### 手柄遥操

```bash
conda activate mujoco_ur5_py312
python teleop/gamepad_teleop.py
```

## 文档结构

| 文档 | 内容 |
|------|------|
| `CLAUDE.md` | 项目地图与架构 |
| `TECHNICAL_REFERENCE.md` | 所有技术参数的单点真相源 |
| `OPERATION.md` | 操作指南 |
| `GRASPNET.md` | GraspNet 专用环境、仿真 RGB-D 识别、候选诊断与多视角补全路线 |
| `SMOLVLA_AUTONOMY_RUNBOOK.md` | SmolVLA 自主执行：先验证推理、再启动下发 |
| `SMOLVLA_SIMULATION_RUNBOOK.md` | SmolVLA → MuJoCo 离线接入：真机 Runbook 前的双 RGB/7D/ONNX 闭环验证 |
| `REPLAY.md` | 原始真机采集与 SmolVLA 执行的 MuJoCo + 双相机回放操作说明 |
| `EXPERIMENTS/2026-08-04-smolvla-autonomy-dry-run.md` | SmolVLA 边缘端双相机/RTDE 60 秒 dry-run 实验记录 |
| `EXPERIMENTS/2026-09-06-smolvla-mujoco-integration.md` | SmolVLA → MuJoCo 接入记录、验证证据与 GPU 阻塞状态 |
| `QUICKSTART_REAL_DATA_COLLECTION.md` | 真机双相机采集的最短安全启动流程 |
| `TROUBLESHOOTING.md` | 问题与解决记录 |
| `HANDOVER.md` | 交接文档与 BC→PPO 路线图（仿真 pick-and-place） |
| `HANDOVER_REAL_HARDWARE.md` | 交接文档：真机迁移（sim/real/mirror、硬件基线、故障指纹） |

## 故障排查

| 问题 | 解决 |
|------|------|
| `Failed to open port` | `sudo usermod -aG dialout $USER && newgrp dialout` |
| 电机不响应 | 检查外部电源、波特率、电机 ID |
| 关节方向反了 | `TECHNICAL_REFERENCE.md §2` + `teleop/gello_driver.py` |
| MuJoCo 窗口不显示 | 确认 `DISPLAY` 变量已设置 |

详细问题记录见 `TROUBLESHOOTING.md`。
