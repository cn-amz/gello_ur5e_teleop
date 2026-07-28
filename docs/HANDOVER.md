# Pick-and-Place 项目交接文档

> **日期**: 2026-07-26
> **环境**: conda `mujoco_ur5_py312` (Python 3.12)
> **仿真**: MuJoCo 3.6.0

---

## 1. 项目概览

在 MuJoCo 仿真中搭建 UR5e + Robotiq 2F-85 + D435i 桌面 Pick-and-Place 系统。

**目标路径**: 先A后B
- **A（已完成）**: 传统规控控制器 → 稳定完成 pick-and-place → 生成示教数据
- **B（待做）**: 用示教数据做 Behavior Cloning → PPO 微调

**前提约束**: UR5e base 朝向和 `UR5E_HOME` 不可改动，场景（桌子/箱子/物体）围绕机械臂调整。

---

## 2. 文件清单

| 文件 | 行数 | 职责 |
|------|------|------|
| `scenes/scene_desktop_pick_place.xml` | 201 | 场景定义：桌子、箱子、瓶子、杯子、光照、相机 |
| `scenes/scene_ur5e_gripper.xml` | 50 | 基础 UR5e 场景（不含物体） |
| `models/gripper_2f85.xml` | 191 | Robotiq 2F-85 夹爪模型 |
| `models/realsense_d435i.xml` | 67 | D435i 相机模型 |
| **`planning/pick_place_controller.py`** | 696 | **核心交付**: 状态机 pick-and-place 控制器 |
| `planning/pick_place_env.py` | 484 | Gymnasium RL 环境（为 PPO 准备） |
| `teleop/pick_place_teleop.py` | 515 | GELLO 遥操 pick-and-place |
| `teleop/gello_teleop.py` | 356 | GELLO 遥操（基础版，无物体交互） |
| `teleop/gamepad_teleop.py` | 486 | 手柄遥操 |
| `teleop/gello_driver.py` | 197 | Dynamixel 硬件驱动 (XL330/XC330) |
| `docs/CLAUDE.md` | — | 项目 codegraph |
| `docs/TECHNICAL_REFERENCE.md` | — | 单点真相源（所有技术参数） |
| `docs/OPERATION.md` | — | 操作指南 |
| `docs/TROUBLESHOOTING.md` | — | 问题记录 |

---

## 3. 场景布局

```
        World Y = 0  (back edge of table)
        ┌─────────────────────────────┐
        │   [UR5e base @ 0,0,0.6]     │  ← 机械臂在桌子后沿中心
        │         arm reaches ↓       │
        │                             │
        │   bottle   cup              │  ← 物体随机生成在 Y:[-0.75, -0.15]
        │   (随机位置)                 │
        │                             │
        │              ┌──────┐       │
        │              │ BIN  │       │  ← 箱子 @ [0.35, -0.70, 0.644]
        │              └──────┘       │     内尺寸 21×17×5 cm
        │                             │
        └─────────────────────────────┘
        World Y = -0.9  (front edge)
        桌子: 1.275m × 0.9m × 0.03m, 表面 z=0.60m
```

### 关键坐标

| 元素 | 位置 |
|------|------|
| UR5e base | `[0, 0, 0.6]` |
| 桌面 | z=0.60, XY: ±0.6375 × [-0.9, 0] |
| 箱子中心 | `[0.35, -0.70, 0.644]` |
| 箱子内半尺寸 | `[0.10, 0.08, 0.025]` → 21×17×5 cm |
| 物体生成 XY | X:[-0.50, 0.50], Y:[-0.75, -0.15], Z=0.67 |
| 瓶子碰撞 | cylinder r=0.028, h=0.08, offset z=0.015 |
| 杯子碰撞 | cylinder r=0.04, h=0.05, offset z=0 |

---

## 4. PickPlaceController 架构

### 4.1 状态机

```
IDLE → APPROACH → DESCEND → GRASP → LIFT → TRANSPORT → RELEASE → DONE → IDLE...
```

| 状态 | 动作 | 转移条件 | 超时 |
|------|------|----------|------|
| IDLE | 机械臂锁在 HOME 位 | 用户按 R 或 auto-loop 触发 | — |
| APPROACH | EE 移动到物体上方 10cm | `∥error∥ < 1.5cm` | 8s |
| DESCEND | EE 下降到物体中心高度 | `∥error∥ < 1.5cm` | 8s |
| GRASP | 闭合夹爪，保持臂位姿 | 0.6s 后检查物体在夹爪附近 | 8s |
| LIFT | EE 垂直提升 15cm | `∥error∥ < 1.5cm` | 8s |
| TRANSPORT | EE 移动到箱子上方 15cm | `∥error∥ < 1.5cm`，检测掉落则 abort | 8s |
| RELEASE | 打开夹爪，第一阶段抬臂 8cm 避开物体，第二阶段保持 | 1.0s 后检查物体是否在箱内 | 8s |
| DONE | 记录结果，等待下一次触发 | auto-loop 或用户按 R | — |

### 4.2 伺服控制

```
测量: error = target_ee_pos - gripper_pinch.xpos
IK:   Jacobian @ attachment_site → DLS solver → dq
执行: q_next = q_current + dq, clip to joint limits
```

**为什么用 attachment_site 算 Jacobian？** gripper_pinch site 在 weld-constrained body 上，不在 UR5e 运动链中，`mj_jacSite` 对其返回全零。attachment_site 在 wrist_3_link 上，Jacobian 有效。pinch 与 attachment 之间的刚性偏移在伺服循环中一阶抵消。

### 4.3 运动学附着 (Kinematic Attachment)

抓取不依赖 MuJoCo 物理接触。GRASP 完成后：
```python
self.data.qpos[obj_addr:obj_addr+3] = pinch_pos + attach_offset
self.data.qvel[obj_vel_addr:obj_vel_addr+6] = 0.0
```
每帧直接将物体位置绑定到夹爪 pinch site，完全绕过摩擦/接触力模拟。释放时解除绑定，物体恢复物理自由落体。

### 4.4 关键参数

```python
PINCH_Z_OFFSET = 0.15       # pinch site 在 attachment_site 下方 ~15cm
APPROACH_HEIGHT = 0.10      # 接近高度（pinch 到物体中心）
GRASP_Z_OFFSET = 0.0        # 抓取偏移（0=物体中心）
LIFT_HEIGHT = 0.15          # 提升高度
BIN_APPROACH_HEIGHT = 0.15  # 箱子上方高度
EE_STEP_SIZE = 0.03         # 每帧最大 EE 位移 (m)
POSITION_THRESHOLD = 0.015  # 到达目标阈值 (m)
GRASP_HOLD_TIME = 0.6       # 闭合后保持时间 (s)
RELEASE_HOLD_TIME = 1.0     # 释放后保持时间 (s)
RELEASE_LIFT = 0.08         # 释放时抬臂高度 (m)
STATE_TIMEOUT = 8.0         # 单状态超时 (s)
DLS_LAMBDA = 0.1            # 阻尼最小二乘系数
```

### 4.5 箱子检测

检查物体**底部**（而非中心）是否在箱内地板上：
```python
# 瓶子: collision offset z=0.015, half-height=0.08
bottom_z = obj_pos.z + 0.015 - 0.08
# 杯子: collision at origin, half-height=0.05
bottom_z = obj_pos.z - 0.05
# 判断: |bottom_z - bin_floor_z| < 0.04 且 XY 在墙壁内
```

---

## 5. GELLO 遥操系统

### 5.1 系统概览

有三套遥操方案，按推荐度排序：

| 方案 | 文件 | 硬件需求 | 适用场景 |
|------|------|----------|----------|
| GELLO 遥操 (pick-and-place) | `pick_place_teleop.py` | GELLO 物理臂 | 采集 pick-and-place 示教数据 |
| GELLO 遥操 (基础) | `gello_teleop.py` | GELLO 物理臂 | 基础臂控制，无物体交互 |
| 手柄遥操 | `gamepad_teleop.py` | 游戏手柄 | 无 GELLO 时的替代方案 |

### 5.2 gello_driver.py — 硬件驱动

Dynamixel XL330/XC330 舵机驱动层：

```
GELLO 物理臂 (6 舵机) ──[Dynamixel SDK, 57600bps]──▶ 关节角度 (rad)
```

| 属性 | 值 |
|------|-----|
| 协议 | Dynamixel Protocol 2.0 |
| 波特率 | 57600 bps |
| 舵机型号 | XL330-M288-T / XC330-M181-T |
| 控制模式 | Position Control (Operating Mode 3) |
| 关节数 | 6 (J0-J5) |

关键方法：
- `connect()` — 扫描总线，初始化舵机
- `read_joint_angles()` — 读取 6 个舵机当前角度
- `torque_enable()` / `torque_disable()` — 力矩开关
- `set_operating_mode(mode)` — 设置控制模式

### 5.3 gello_teleop.py — 基础遥操主程序

**三阶段遥操流程**：

```
WAITING ──(GELLO 接近 HOME 或按 SPACE)──▶ RAMPING ──(1s cosine 缓动)──▶ TELEOP
```

| 阶段 | 行为 |
|------|------|
| WAITING | UR5e 锁在 HOME，等待 GELLO 对齐（误差 < ~17°）或按 SPACE 强制进入 |
| RAMPING | 1 秒 cosine 缓动从 HOME → GELLO 当前位置 |
| TELEOP | 60Hz 全速跟踪 GELLO 关节角度 |

**关节映射** (GELLO → UR5e)：

```
方向:   [1, 1, 1, 1, 1, 1]  # 全部同向 (新版)
偏移:   [-π, 0, -π, -π/2, -π, -π/2]  # 弧度
平滑:   α=0.03 (EMA 滤波), 60Hz
```

**键盘控制**：

| 键 | 功能 |
|---|------|
| SPACE | 强制进入遥操 |
| G | 夹爪开关 (ctrl 0↔255) |
| C | 切换 D435i / Free 视角 |
| Ctrl+C | 退出 |

**架构要点**：
- Re-parenting 在 `__init__` 中完成（gripper→wrist_3_link, D435i→wrist_3_link）
- 直接设置 `data.ctrl[actuator_ids]` = target_qpos（位置控制模式）
- Gripper 通过 `data.ctrl[gripper_actuator_id]` = 0 或 255 控制

### 5.4 pick_place_teleop.py — Pick-and-Place 遥操

在 `gello_teleop.py` 基础上增加了物体交互能力：

| 新增功能 | 键 | 说明 |
|----------|-----|------|
| 物体随机化 | R | 重新随机放置所有物体 |
| 物体传送 | T | 将选中物体传送到夹爪下方 |
| 物体选择 | 1-2 | 选择活跃物体 |
| 自动抓取 | B | 物体靠近 pinch site 时自动闭合夹爪 |
| 状态打印 | P | 打印 EE 和所有物体位置 |
| 回 HOME | H | 机械臂复位到 HOME |

**物体管理**：
- `randomize_objects()` — 在桌子范围内随机放置
- `teleport_object_to_ee()` — 传送物体到 pinch site 下方 4cm
- `check_grasp_proximity()` — 检测物体是否在夹爪 4cm 范围内
- `check_in_bin()` — 检测物体是否在箱子内

**自动抓取模式** (B 键切换)：
```python
if auto_grasp and not gripper_closed:
    near, obj_name = check_grasp_proximity()  # 检测 4cm 内物体
    if near:
        gripper_closed = True  # 自动闭合
```

### 5.5 gamepad_teleop.py — 手柄遥操

无需 GELLO 硬件的替代控制方案：

| 手柄控件 | 映射 |
|----------|------|
| 左摇杆 X/Y | EE 世界 XY 移动 |
| 右摇杆 Y | EE 世界 Z 移动 |
| LB / RB | 夹爪开/关 |
| A / B / X / Y | 预设姿态 / 功能键 |

**控制模式**：Delta EE 控制，通过 DLS IK 转换为关节角度。

### 5.6 Re-parenting 参数

所有遥操/控制程序统一使用相同的 re-parenting 参数将 gripper 和 D435i 挂到 UR5e wrist_3_link，详见 `TECHNICAL_REFERENCE.md §3`。

---

## 6. 已解决的问题（控制器相关）

| 问题 | 根因 | 修复 | 涉及文件 |
|------|------|------|----------|
| 夹爪抓不住瓶子 | 2F-85 闭合间距 5.3cm ≈ 瓶碰撞直径 5.2cm → 1mm 间隙 | 瓶碰撞半径 0.026→0.028 (直径 5.6cm) | scene XML |
| Pinch Jacobian 全零 | pinch site 在 weld body 上，非运动链 | 用 attachment_site 计算 Jacobian | controller |
| GRASP 时臂塌陷 | 位置到达后未保持 qpos，重力下拉 | `_hold_arm_position()` + 显式 set qpos | controller |
| RELEASE 后物体不落 | 夹爪挡住物体下落路径 | 释放第一阶段抬臂 8cm | controller |
| 箱内检测假阴性 | 检查物体中心 Z，16cm 高瓶超出墙高 | 改为检查物体底部 Z | controller |
| gripper forcerange 不够 | `-5 5` 力太小 | 改为 `-15 15`，gainprm 加倍 | gripper_2f85.xml |

---

## 7. 运行方式

```bash
cd /home/kaly-guo/CodeSpcae/gello_teleop
conda activate mujoco_ur5_py312

# 交互模式（按 R 启动一个周期）
python planning/pick_place_controller.py

# 自动循环 + 录制示教数据
python planning/pick_place_controller.py --auto --record

# GELLO 遥操（需要硬件）
python teleop/pick_place_teleop.py

# 手柄遥操
python teleop/gamepad_teleop.py
```

所有运行命令需从项目根目录（`gello_teleop/`）执行。

**键盘控制**（controller）:

| 键 | 功能 |
|---|------|
| R / Enter | 启动一个 pick-and-place 周期 |
| A | 切换自动循环模式 |
| C | 切换相机（Free / D435i / Overview） |
| D | 切换录制开关 |
| ESC | 退出 |

### 录制数据格式

录制文件保存为 `demos/demos_YYYYMMDD_HHMMSS.pkl`：

```python
# 每个 episode = 一个完整周期
{
    "target": "bottle",        # 目标物体名
    "steps": [
        {
            "ee_pos": ndarray(3),       # gripper_pinch 世界坐标
            "gripper": 1.0 or 0.0,      # 夹爪状态
            "target_object": "bottle",
            "object_pos": ndarray(3),    # 物体世界坐标
            "target_ee": ndarray(3),     # 当前目标 EE 位置
            "state": "APPROACH",         # 状态机状态名
        },
        ...
    ]
}
```

---

## 8. 后续路线图（A→B）

### 阶段 A 已完成
- [x] 场景搭建（桌子 + 箱子 + 2 物体）
- [x] 箱子放大（12×10 → 21×17 cm）
- [x] 传统规控控制器（6 状态机 + DLS IK + 运动学附着）
- [x] 控制器验证（4/4 成功率）
- [x] 示教数据录制基础设施

### 阶段 B 待做

1. **收集示教数据**
   ```bash
   python pick_place_controller.py --auto --record
   ```
   建议收集 50-100 条成功轨迹，覆盖不同物体位置。

2. **数据预处理**
   - 将 `.pkl` 转为 `(obs, action)` 对
   - obs 格式与 `pick_place_env.py._get_obs()` 对齐（25 维向量）
   - action 格式: `[dx, dy, dz, gripper_cmd]`

3. **Behavior Cloning (BC)**
   - 用录制数据训练一个策略网络（MLP 或轻量 CNN）
   - 输入: observation → 输出: action
   - 损失: MSE(action, expert_action)
   - 框架: PyTorch 或 Stable-Baselines3

4. **PPO 微调**
   - 用 BC 模型初始化 PPO 策略
   - 环境: `pick_place_env.py` (Gymnasium 接口已就绪)
   - 奖励函数已预置（分段奖励：接近/抓取/提升/运输/成功）
   - 可使用域随机化（`domain_randomization=True`）

### `pick_place_env.py` 接口速查

```python
env = PickPlaceEnv(render_mode=None, domain_randomization=True)
obs, info = env.reset()            # obs: 25-dim flat vector
obs, reward, term, trunc, info = env.step(action)  # action: [dx,dy,dz,grip]
```

- Observation: `[ee_pos(3), ee_quat(4), gripper(1), target_pos(3), target_vel(3), distractor_pos(3), bin_pos(3), bin_dir(2)]`
- Action: `[dx, dy, dz, gripper_cmd]` — dx/dy/dz ∈ [-0.05, 0.05], gripper ∈ [-1, 1]
- 最大步数: 200, 策略间隔: 10 物理步

---

## 9. 依赖关系

```
planning/pick_place_controller.py
  ├── scenes/scene_desktop_pick_place.xml
  │     ├── ../../code/mujoco_menagerie/universal_robots_ur5e/ur5e.xml
  │     ├── models/gripper_2f85.xml
  │     └── models/realsense_d435i.xml
  └── (standalone, 不依赖 teleop/)

planning/pick_place_env.py
  └── scenes/scene_desktop_pick_place.xml (同上)

teleop/pick_place_teleop.py
  ├── scenes/scene_desktop_pick_place.xml (同上)
  └── gello_driver.py (可选, 同级 teleop/ 目录)
```

网格文件路径:
- UR5e: `assets/`（软链接到 `../code/mujoco_menagerie/universal_robots_ur5e/assets/`）
- Gripper: `models/gripper_2f85.xml` → mesh 在 `assets/` + `../../code/mujoco_menagerie/robotiq_2f85/assets/`
- 物体: `objects/`（软链接到 `../code/catch_it1/assets/objects/`）

---

## 10. 注意事项

1. **UR5E_HOME 和 base 朝向不可修改** — 所有场景调整只能动桌子/箱子/物体。
2. **Re-parenting 发生在 Python `__init__`** 而非 XML — gripper 和 D435i 通过 `body_parentid` 动态挂到 wrist_3_link。`mj_resetData` 后需重新设置 `body_pos[base_id]`。参数值详见 `TECHNICAL_REFERENCE.md §3`。
3. **运动学附着是仿真取巧** — 真实部署时需要物理抓取策略。BC→PPO 阶段可在仿真中继续使用此方式。
4. **gripper_pinch 的 Jacobian 不可用** — 始终用 attachment_site 做 IK，在 pinch 处测量误差。详见 `TECHNICAL_REFERENCE.md §8.3`。
5. **物体碰撞半径是关键** — 瓶子 `r=0.028`（直径 5.6cm）必须大于夹爪闭合间隙（~5.3cm）才有接触。如需更换物体，注意验证。
6. **技术参数单点真相源** — 所有共享参数（关节定义、坐标系、re-parenting、硬件配置、场景常量）统一在 `TECHNICAL_REFERENCE.md` 管理。
