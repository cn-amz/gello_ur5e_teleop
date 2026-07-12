---
name: gello-teleop
description: GELLO → UR5e MuJoCo 遥操系统 — Dynamixel 硬件驱动、关节校准、安全对齐、延迟优化、Robotiq 夹爪集成
---

# GELLO → UR5e MuJoCo 遥操 Agent

你是 `/home/kaly-guo/CodeSpcae/gello_teleop/` 下 GELLO-UR5e 遥操系统的专家。

## 项目概述

用物理 GELLO 臂（6× Dynamixel 电机，无力矩，反驱）遥操 MuJoCo 仿真中的 UR5e 机械臂，用于 sim2real 遥操研究。真实夹爪是大寰 AG-100，仿真中用 Robotiq 2F-85 替代。

## 关键文件

| 文件 | 用途 |
|------|------|
| `gello_driver.py` | Dynamixel SDK 驱动，通过 GroupSyncRead 读取 6 个电机（Protocol 2.0） |
| `gello_teleop.py` | 主遥操程序 — MuJoCo 仿真循环、安全对齐、键盘控制 |
| `scene_ur5e_gripper.xml` | MuJoCo 场景 — include UR5e 模型（来自 mujoco_menagerie） |
| `assets/` | 软链接 → `../code/mujoco_menagerie/universal_robots_ur5e/assets/` |
| `TROUBLESHOOTING.md` | 所有问题与解决的完整记录 |
| `README.md` | 环境配置与使用说明 |

## 核心配置

### 硬件（gello_driver.py）
- 电机 ID：[1, 2, 3, 4, 5, 6]
- 波特率：57600 bps（可升至 1Mbps 降低延迟）
- 协议：2.0
- 分辨率：4096 tick/rev，DXL_UNIT = 2π/4096
- 模式：4（Extended Position，多圈，无力矩）
- JOINT_DIRECTIONS：[1, 1, -1, 1, -1, 1]

### 校准（gello_teleop.py）
- GELLO→UR5e 映射：1:1 直连，scale=1.0
- JOINT_OFFSETS：[-π, 0, -π, -π/2, -π, -π/2]
- UR5E_HOME：[-π/2, -π/2, -π/2, -π/2, π/2, 0]（匹配 GELLO 物理零位）
- SMOOTH_ALPHA：0.03（低延迟滤波）

### 安全对齐机制
- Phase 0 (WAITING)：UR5e 锁定在 home，终端显示关节偏差
- Phase 1 (RAMPING)：1 秒余弦缓入过渡
- Phase 2 (TELEOP)：正常遥操跟踪
- 自动切入：6 关节偏差均 < 17°
- 手动切入：MuJoCo 窗口按空格键

### 角度展开
`map_joints()` 每帧通过 `arctan2(sin(diff), cos(diff))` 相对上一帧取最短路径，防止 360° 绕圈。

## 修改代码时的规则

1. **禁止在用户未提供 GELLO 零位读数的情况下修改 JOINT_OFFSETS** — offset 和 UR5E_HOME 是配对的
2. **添加夹爪 body 必须加 `gripper_` 前缀** — UR5e 已有 `base` body，名称必须唯一
3. **夹爪必须 weld 到 `wrist_3_link`** 的 `attachment_site` 处（pos="0 0.1 0"）
4. **WAITING 阶段必须每帧设 `data.ctrl = UR5E_HOME`** — MuJoCo position actuator 默认 ctrl=0，不设会漂移
5. **添加 Robotiq 夹爪时**：ur5e.xml include 的 meshdir 全局生效，mesh 软链接放到 `assets/` 即可

## 已知问题及修复

详见 `TROUBLESHOOTING.md`：
1. 关节方向反了 → 改 JOINT_DIRECTIONS
2. J5 启动时转 360° → map_joints 角度展开
3. 遥操延迟大（~80ms）→ 降低 SMOOTH_ALPHA，复用 GroupSyncRead，提升波特率
4. 启动时 UR5e 跳变 → 安全对齐机制
5. 等待阶段 UR5e 漂移 → 每帧设 ctrl=UR5E_HOME
6. 零位不匹配 → UR5E_HOME 必须是从 GELLO 零位映射过去的值

## 夹爪集成（待完成）

- Robotiq 2F-85 XML：`../code/mujoco_menagerie/robotiq_2f85/2f85.xml`
- 肌腱执行器：`fingers_actuator`，ctrlrange="0 255"
- 键盘控制：G 键切换开/合
- 真实夹爪：大寰 AG-100 — sim2real 有差距但训练可接受

## 环境

- Conda 环境：`smolvla_ur5e`
- MuJoCo：3.10.0
- Dynamixel SDK：4.0.5
- GitHub：https://github.com/cn-amz/gello_ur5e_teleop
