---
name: gello-teleop
description: GELLO → UR5e 遥操系统 — Dynamixel 硬件驱动、关节校准、安全对齐、sim/real/mirror 后端、RTDE 真机控制、DH AG-100 夹爪
---

# GELLO → UR5e 遥操 Agent

你是 `/home/kaly-guo/CodeSpcae/gello_teleop/` 下 GELLO-UR5e 遥操系统的专家。

## 项目概述

用物理 GELLO 臂（7× Dynamixel 电机，无力矩，反驱；6 臂关节 + 1 夹爪）遥操 UR5e，用于 sim2real 遥操研究。

遥操目标由 `--target` 选择：

| target | 机械臂 | 夹爪 | 用途 |
|--------|--------|------|------|
| `sim`（默认） | MuJoCo | Robotiq 2F-85（仿真替代） | 开发、调试映射 |
| `real` | 真实 UR5e（RTDE） | 真实 DH AG-100（Modbus-RTU） | 真机遥操 |
| `mirror` | 真实 UR5e + MuJoCo 同步显示 | 同 `real` | **推荐的真机模式**，可视化真机目标 |

`sim` 路径的行为与引入 backend 抽象之前逐位一致（由 `test_sim_regression.py` 守护）。

## 关键文件

| 文件 | 用途 |
|------|------|
| `teleop/gello_driver.py` | Dynamixel SDK 驱动，GroupSyncRead 读 7 个电机（Protocol 2.0）；端口经 `/dev/gello` 别名解析 |
| `teleop/gello_teleop.py` | 主遥操程序 — 统一循环、映射、安全对齐、键盘控制、`--target` 开关 |
| `teleop/real/backends.py` | `SimBackend` / `RealBackend` / `MirrorBackend`，`make_backend()` 工厂 |
| `teleop/real/ur_rtde_robot.py` | UR5e RTDE 封装（control / receive / io / dashboard） |
| `teleop/real/safety.py` | 七级安全滤波管线（`--selftest` 可离线自检） |
| `teleop/real/dh_gripper.py` | DH AG-100 Modbus-RTU 驱动（`--selftest --offline-only` 可离线自检） |
| `teleop/real/config.py` | 真机全部可调参数（IP、限速、软限位、切入门限） |
| `teleop/real/check_hardware.py` | **只读**硬件诊断，绝不下发运动指令 |
| `teleop/real/run_tests.py` | L0 无硬件测试总闸，跑全部 5 个套件 |
| `scenes/scene_ur5e_gripper.xml` | 基础 MuJoCo 场景 |
| `assets/` | 软链接 → `../code/mujoco_menagerie/universal_robots_ur5e/assets/` |
| `docs/TECHNICAL_REFERENCE.md` | 所有技术参数的单点真相源（真机见 §9） |
| `docs/OPERATION.md` | 操作手册，含真机起飞前检查表 |
| `docs/TROUBLESHOOTING.md` | 所有问题与解决的完整记录 |

## 核心配置

硬件配置、关节映射、校准参数等所有技术常量统一在 `docs/TECHNICAL_REFERENCE.md §2`（仿真/映射）和 `§9`（真机）管理。**本文件不复制常量数值** — 历史上这里的副本和代码不一致过，读值请一律去 TECHNICAL_REFERENCE 或直接读代码：

- `JOINT_DIRECTIONS` → `teleop/gello_driver.py`
- `JOINT_SCALES` / `JOINT_OFFSETS` / `UR5E_HOME` / `SMOOTH_ALPHA` → `teleop/gello_teleop.py`
- 真机限速、软限位、切入门限 → `teleop/real/config.py`

### 安全对齐机制
- Phase 0 (WAITING)：机械臂锁定在参考位姿，终端显示关节偏差
- Phase 1 (RAMPING)：余弦缓入过渡
- Phase 2 (TELEOP)：正常遥操跟踪
- 切入参考位姿：`sim` = `UR5E_HOME`；`real`/`mirror` = 实测 `getActualQ()`
- 自动切入：仅 `sim`。`real`/`mirror` **永不自动切入**，必须人按键
- 手动切入：MuJoCo 窗口空格键 / 无头模式终端回车
- 解除：ESC 或 X 键（无头模式输入 `x`），任何 backend 报错自动解除

### 角度展开
`map_joints()` 每帧通过 `arctan2(sin(diff), cos(diff))` 相对上一帧取最短路径，防止 360° 绕圈。

## 修改代码时的规则（通用）

1. **禁止在用户未提供 GELLO 零位读数的情况下修改 JOINT_OFFSETS** — offset 和 UR5E_HOME 是配对的
2. **添加夹爪 body 必须加 `gripper_` 前缀** — UR5e 已有 `base` body，名称必须唯一
3. **夹爪必须 weld 到 `wrist_3_link`** 的 `attachment_site` 处（pos="0 0.1 0"）
4. **WAITING 阶段必须每帧设 `data.ctrl = UR5E_HOME`** — MuJoCo position actuator 默认 ctrl=0，不设会漂移
5. **添加 Robotiq 夹爪时**：ur5e.xml include 的 meshdir 全局生效，mesh 软链接放到 `assets/` 即可
6. **改映射或循环时必须重跑 `python teleop/real/run_tests.py`** — `test_sim_regression.py` 会逐位比对 `map_joints`，仿真行为不允许漂移

## 修改代码时的规则（真机，不可协商）

这些规则的代价是真实机械臂的运动。违反其中任何一条都可能造成硬件损坏或人身伤害。

7. **绝不绕过 `SafetyFilter`** — 送到 `servoJ` 的每一个目标都必须先过 `filter.step()`。禁止"临时"直连、禁止为了调试注释掉滤波，需要放宽就改 `real/config.py` 里的参数。
8. **绝不用 `servoJ` 回 home** — `servoJ` 是流式伺服，单点大跳变会被机器人当作瞬时指令。回 home 一律用 `moveJ`（带减速规划）。
9. **每条退出路径都必须 `servoStop`** — 正常退出、异常、Ctrl-C、断连、自动解除，全部要走到 `servoStop()` 再 `stopScript()`。半开的伺服流靠 watchdog 收尾是最后防线，不是设计。
10. **`real`/`mirror` 永不自动切入**，且切入参考位姿必须是实测 `getActualQ()`，不是 `UR5E_HOME` — 真机可能停在任何位置，拿 `UR5E_HOME` 当参考等于假设它已经在 home。
11. **`RealBackend.hold()` 不发任何运动指令，但必须调 `keep_alive()`** — WAITING 阶段真机应当静止；沿用仿真那套"每帧重发目标"会把机器人钉在一个目标上，操作者手动移动 GELLO 时反而被伺服抵抗。这和规则 4（仿真必须每帧发）**方向相反**，别把两者混起来。

    但"什么都不发"也是错的，而且这个错误在 2026-07-27 实际发生过：`connect()` 注册的 RTDE watchdog 在输入断流时的动作是**关停控制脚本**，所以静默的 WAITING 阶段会在 1/`WATCHDOG_MIN_FREQUENCY` = 0.1s 内杀掉脚本。实测 12s 静默后 `isProgramRunning` 变 False，随后 1187 条 servoJ 全部被拒，并且这次关停本身还触发了 PROTECTIVE_STOP。`keep_alive()` 只踢狗、不带目标，所以它保活但不可能移动机器人 —— 绝不要把它"简化"成一条发往实测位姿的 servoJ，那是运动指令。

    不变量是**每帧覆盖**：切入后的任何一帧都不能让控制器收不到 RTDE 输入。servoJ 算覆盖，踢狗也算；地板否决靠重发保持的目标满足它。由 test_backends 的 [8]/[8b] 守住。
12. **安全滤波第 2 级（跳变检测）必须比对 `prev_input`，不是 `prev_target`** — 限速本身就会让 target 滞后于 input，用 `prev_target` 会把正常的快速运动误判成坏包。两个参考点的区别见 `safety.py` 顶部注释和 `TECHNICAL_REFERENCE.md §9.5`。
13. **仿真/真机关节约定不一致时改 `SIM_TO_REAL_SIGN` / `SIM_TO_REAL_OFFSET`，绝不改 `JOINT_OFFSETS`** — 后者是 GELLO↔仿真的标定结果，改它会同时破坏仿真遥操。
14. **`check_hardware.py` 只能读，不能动** — 它用 `RTDEReceiveInterface`（不上传控制脚本），夹爪用 `connect(initialize=False)`（初始化会做标定扫动）。往里加检查项时保持这个性质。
15. **硬件不在场时报 SKIP，不报 PASS** — 缺硬件的诊断输出必须能一眼看出"没验证"和"验证通过"的区别。
16. **速度上限必须配合刹车约束 `v ≤ sqrt(2·a·|误差|)`** — 只加速度限幅不加这一项，限幅器会在目标附近极限环振荡而不收敛。

## 真机上线顺序

| 层级 | 命令 | 需要什么 |
|------|------|----------|
| L0 | `python teleop/real/run_tests.py` | 无硬件 |
| L1 | `python -m teleop.real.check_hardware` | 硬件接上、上电，只读 |
| L2 | `--target mirror --dry-run` | GELLO + 网络，不发运动 |
| L3 | `--target mirror` | 全部，急停在手 |

任一层不过就不要往下走。详见 `docs/OPERATION.md`。

## 已知问题及修复

详见 `TROUBLESHOOTING.md`：
1. 关节方向反了 → 改 JOINT_DIRECTIONS
2. J5 启动时转 360° → map_joints 角度展开
3. 遥操延迟大（~80ms）→ 降低 SMOOTH_ALPHA，复用 GroupSyncRead，提升波特率
4. 启动时 UR5e 跳变 → 安全对齐机制
5. 等待阶段 UR5e 漂移 → 每帧设 ctrl=UR5E_HOME
6. 零位不匹配 → UR5E_HOME 必须是从 GELLO 零位映射过去的值
7. 快速运动被误判为坏包并踢出操作者 → 跳变检测改比对 `prev_input`，并新增第 2b 级"跟踪滞后"独立解除（见规则 12）

## 夹爪控制

- **物理输入**：GELLO 电机 7（J6）旋转角度 → 归一化开合度
  - J6=27.9° → 全开，J6=-34.9° → 全闭
  - 仿真：`ctrl = (27.9 - j6_deg) / 62.8 × 255`（Robotiq `fingers_actuator`，ctrlrange 0-255）
  - 真机：同一归一化量 → AG-100 position 0-1000（**方向相反**，见 §9.7）
- **无 J6 时**：`gripper_ctrl_from_j6()` 返回 `None`，回落到 G 键切换
- Robotiq 2F-85 XML：`../code/mujoco_menagerie/robotiq_2f85/2f85.xml`
- ⚠️ AG-100 寄存器地址来自厂商通用表（AG-95/AG-100/PGC），**本地无法交叉验证**，必须在夹爪接上后跑一次在线 selftest 确认

## 环境

- Conda 环境：`smolvla_ur5e`（唯一同时具备 mujoco / dynamixel_sdk / ur_rtde / pyserial / numpy 的环境）
- MuJoCo：3.10.0
- Dynamixel SDK：4.0.5
- `ur_rtde` / `pyserial`：真机专用，**必须懒加载** — `--target sim` 在缺这两个库的环境里也要能跑
- 串口别名：`/dev/gello`、`/dev/dh_gripper`（两个适配器都是 FTDI FT232R，`ttyUSB` 编号会随插拔顺序变，udev 别名是唯一可靠寻址方式）
- GitHub：https://github.com/cn-amz/gello_ur5e_teleop
