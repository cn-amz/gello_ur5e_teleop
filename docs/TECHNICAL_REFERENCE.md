# Technical Reference

> 项目所有共享技术参数的单点真相源。修改参数时只在此处更新，其他文档引用此文件。

## 1. UR5e 关节参数

### 1.1 关节定义

| 编号 | 关节名 | 类型 | 轴 | 范围 | Actuator 名 |
|------|--------|------|----|------|------------|
| J0 | `shoulder_pan` | size3 | Z (竖直) | ±180° | `shoulder_pan` |
| J1 | `shoulder_lift` | size3 | Y (水平) | ±180° | `shoulder_lift` |
| J2 | `elbow` | size3_limited | Y | ±180° | `elbow` |
| J3 | `wrist_1` | size1 | Y | ±180° | `wrist_1` |
| J4 | `wrist_2` | size1 | Z | ±180° | `wrist_2` |
| J5 | `wrist_3` | size1 | Y | ±180° | `wrist_3` |

### 1.2 UR5E_HOME

```python
UR5E_HOME = np.array([-np.pi/2, -np.pi/2, -np.pi/2, -np.pi/2, np.pi/2, 0.0])
```

**不可修改** — 匹配 GELLO 物理零位和场景布局。

### 1.3 wrist_3_link 坐标系 @ UR5E_HOME

```
wrist +X → 右  (world +X)
wrist +Y → 下  (world -Z)  ← 工具方向
wrist +Z → 后  (world -Y, 指向臂本体)
```

---

## 2. GELLO 遥操硬件配置

### 2.1 电机参数

| 参数 | 值 |
|------|-----|
| 电机型号 | XL330-M288-T / XC330-M181-T |
| 电机 ID | [1, 2, 3, 4, 5, 6] |
| 波特率 | 1000000 bps（1Mbps，需 Wizard 修改电机） |
| 协议 | Dynamixel Protocol 2.0 |
| 分辨率 | 4096 tick/rev |
| 控制模式 | 4 (Extended Position, 多圈, 无力矩) |

### 2.2 关节映射 (GELLO → UR5e)

```python
GELLO_TO_UR5E_MAP = [0, 1, 2, 3, 4, 5]   # 1:1 直连
JOINT_SCALES = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

### 2.3 Joint Directions & Offsets

```python
JOINT_DIRECTIONS = [1, 1, -1, 1, 1, 1, 1]   # gello_driver.py (J4 已修正方向)

# 2026-07-27 更新：更换舵机后标定（二次调整）
JOINT_OFFSETS = [
    -np.pi,             # J0: UR5e -90° | GELLO ~88.7°   → offset -180°
    -3 * np.pi / 2,     # J1: UR5e -90° | GELLO ~170.9°  → offset -270°
     0.0,               # J2: UR5e -90° | GELLO ~-89.1°  方向-1 → offset  0°
     np.pi / 2,         # J3: UR5e -90° | GELLO ~-177.5° → offset  +90°
     np.pi,             # J4: UR5e  90° | GELLO ~89.3°   方向+1 → offset +180°
    -np.pi / 2,         # J5: UR5e   0° | GELLO ~90.4°   → offset  -90°
]
```

映射公式：`UR5e_target = GELLO_angle * JOINT_DIRECTIONS[i] * JOINT_SCALES[i] + JOINT_OFFSETS[i]`

### 2.4 平滑参数

```python
SMOOTH_ALPHA = 0.03    # EMA 滤波系数, 60Hz
```

### 2.5 零位校准方法

1. 手动把 GELLO 摆到期望零位
2. `python gello_driver.py` 读取六关节角度
3. 反算 JOINT_OFFSETS：`offset = UR5E_HOME_target - GELLO_reading`
4. 取整到 π/2 的倍数
5. 更新 UR5E_HOME 为映射后的值

### 2.6 Gripper 通过 J6（电机 7）控制

```python
GRIPPER_J6_OPEN_DEG = 27.9       # J6 角度，夹爪全开 → ctrl=0
GRIPPER_J6_CLOSED_DEG = -34.9    # J6 角度，夹爪全闭 → ctrl=255
```

映射公式：
```
ctrl = clamp((27.9 - j6_deg) / 62.8 × 255, 0, 255)
```

无 GELLO 硬件时 G 键切换开/关，有 GELLO 时 J6 自动映射。

---

## 3. Re-parenting 参数

所有 Python 程序（teleop / controller / env）统一使用以下参数将 gripper 和 D435i 挂到 UR5e wrist_3_link。

### 3.1 Gripper → wrist_3_link

```python
body_parentid[gripper_base_mount] = wrist_3_link.id
body_pos[gripper_base_mount] = [0.0, 0.1, 0.0]       # wrist +Y 方向 10cm
body_quat[gripper_base_mount] = [-1.0, 1.0, 0.0, 0.0]
```

### 3.2 D435i → wrist_3_link

```python
body_parentid[d435i] = wrist_3_link.id
body_pos[d435i] = [0.0, 0.13, 0.1]                    # wrist +Y 13cm, +Z 10cm
body_quat[d435i] = [0.0, 0.0, 0.707107, 0.707107]
```

### 3.3 UR5e base → table

所有程序在 `__init__` 中执行：
```python
base_id = model.body("base").id
model.body_pos[base_id] = [0.0, 0.0, TABLE_Z]  # 0.60m
```

注意：`mj_resetData` 会重置 body_pos，之后必须重新设置 base_id 的位置。

---

## 4. Robotiq 2F-85 夹爪

### 4.1 控制范围

```xml
<general name="gripper_fingers" tendon="gripper_split"
        ctrlrange="0 255" forcerange="-15 15"
        gainprm="0.627451 0 0" biasprm="0 -100 -10"/>
```

### 4.2 控制值映射

| 控制值 | 状态 |
|--------|------|
| ctrl=0 | 全开 |
| ctrl=255 | 全关 |

### 4.3 关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| 闭合指尖间距 | ~5.3cm | 物理限位 |
| 力范围 | -15 ~ 15 N | 从 -5~5 提升 |
| 肌腱 | `gripper_split` | 左右对称分配力，coef=0.5 |
| 等式约束 | `joint1==joint2` polycoef="0 1 0 0 0" | 同步左右驱动器 |

---

## 5. D435i 相机参数

### 5.1 规格

| 参数 | 值 |
|------|-----|
| 分辨率 | 640×480 |
| 垂直 FOV | 42°（匹配 D435i RGB） |
| 网格尺寸 | 90×25×25mm |
| 碰撞盒 | `0.045 × 0.0125 × 0.0125` @ pos `[0.02, 0, 0]` |

### 5.2 机体轴定义

```
D435i +X = 前方（镜头面）
D435i +Y = 右侧
D435i +Z = 顶部
```

### 5.3 安装参数

挂载到 `wrist_3_link`：
```
位置:  [0, 0.13, 0.1]    # wrist +Y 13cm(工具方向), +Z 10cm(上方)
姿态:  [0, 0, 0.707107, 0.707107]  # = q_z(180°) * q_x(90°)
```

姿态效果：
- Body +X（镜头）→ wrist +Y = 工具方向（朝下）
- Body +Z（顶部）→ wrist +X（右侧，远离臂体）

相机本身（`realsense_d435i.xml`）的 quat: `[0, 1, 0, 0]` = q_x(180°)
- 相机 -Z（视线）→ body +Z → wrist +Y = 朝下

---

## 6. MuJoCo 四元数组合规则

### 6.1 规则

MuJoCo 四元数 `q = q_a * q_b`：先应用 q_b 再 q_a（右→左）。

- **左乘** = 绕世界/父帧轴旋转
- **右乘** = 绕机体轴旋转

保持镜头方向不变 → 只能在机体 X 轴上旋转（右乘）。

### 6.2 应用示例

D435i 挂载：
```
父节点 wrist_3_link → 需要镜头朝下, 偏右
quat = [0, 0, 0.707107, 0.707107]
= 绕 Z 旋转 180°(右乘) * 绕 X 旋转 90°(右乘)
```

---

## 7. 场景布局常量

### 7.1 桌子

| 参数 | 值 |
|------|-----|
| 尺寸 | 1.275m × 0.9m × 0.03m |
| 桌面 Z | 0.60m (TABLE_Z) |
| XY 范围 | x ∈ [-0.6375, 0.6375], y ∈ [-0.9, 0.0] |
| UR5e base | [0, 0, 0.6]（桌面后沿中心） |

### 7.2 箱子（Target Bin）

```python
BIN_CENTER = np.array([0.35, -0.70, TABLE_Z + 0.044])  # [0.35, -0.70, 0.644]
BIN_HALF_SIZE = np.array([0.10, 0.08, 0.025])            # 内尺寸 21×17×5 cm
```

箱底 Z 检测：`bin_floor_z = BIN_CENTER[2] - BIN_HALF_SIZE[2]` = 0.619m

### 7.3 物体生成

```python
SPAWN_X_RANGE = (-0.50, 0.50)
SPAWN_Y_RANGE = (-0.75, -0.15)
SPAWN_Z = TABLE_Z + 0.07  # 0.67m（桌面以上 7cm）
```

### 7.4 碰撞几何参数

| 物体 | 类型 | 半径 | 半高 | Offset Z | 摩擦系数 |
|------|------|------|------|----------|----------|
| 瓶子 | cylinder | 0.028 | 0.08 | +0.015 | 0.7 0.3 0.1 |
| 杯子 | cylinder | 0.04 | 0.05 | 0 | 0.6 0.2 0.1 |

瓶子底部 Z 检测：`bottom_z = obj_pos.z + 0.015 - 0.08`
杯子底部 Z 检测：`bottom_z = obj_pos.z - 0.05`

---

## 8. PickPlaceController 参数

### 8.1 状态机参数

```python
APPROACH_HEIGHT = 0.10       # 接近高度（pinch 到物体中心, m）
GRASP_Z_OFFSET = 0.0         # 抓取偏移（0=物体中心, m）
LIFT_HEIGHT = 0.15           # 提升高度 (m)
BIN_APPROACH_HEIGHT = 0.15   # 箱子上方高度 (m)
EE_STEP_SIZE = 0.03           # 每帧最大 EE 位移 (m)
POSITION_THRESHOLD = 0.015   # 到达目标阈值 (m)
GRASP_HOLD_TIME = 0.6        # 闭合后保持时间 (s)
RELEASE_HOLD_TIME = 1.0      # 释放后保持时间 (s)
RELEASE_LIFT = 0.08          # 释放时抬臂高度 (m)
STATE_TIMEOUT = 8.0          # 单状态超时 (s)
```

### 8.2 伺服控制

```python
PINCH_Z_OFFSET = 0.15   # pinch site 在 attachment_site 下方 ~15cm
DLS_LAMBDA = 0.1         # 阻尼最小二乘系数
```

伺服循环：
```
error = target_ee_pos - gripper_pinch.xpos
dq = J_pos^T @ (J_pos @ J_pos^T + λ²I)⁻¹ @ error  # attachment_site Jacobian
q_next = q_current + dq
```

### 8.3 已知约束

- **gripper_pinch 的 Jacobian 不可用** — pinch site 在 weld body 上，非 UR5e 运动链，`mj_jacSite` 返回全零。始终用 `attachment_site` 做 IK，在 pinch 处测量误差。
- **运动学附着是仿真取巧** — 抓取不依赖物理接触，直接设置 `data.qpos[obj] = pinch_pos + offset`。真实部署需要物理抓取策略。

---

## 9. 真实硬件（UR5e + DH AG-100）

所有常量在 `teleop/real/config.py`，本节是它的说明，不是第二份真相源。
改参数改那个文件，本节同步更新。

**§9.4–§9.11 是这些事实的唯一规范源。** 其他文档（操作手册、交接文档等）如需引用，
请指向本节对应小节，不要复制表格 —— 复制即产生第二份真相源，改一处忘一处必然漂移
（`docs/OPERATION.md` 曾把控制频率写成过时的 100 Hz，实际是 50 Hz）。

### 9.1 运行环境

真机需要 conda 环境 **`smolvla_ur5e`**（不是 `mujoco_ur5_py312`）。
只有它同时装了 `mujoco`、`dynamixel_sdk`、`pyserial`、`ur_rtde`：

| 库 | mujoco_ur5_py312 | smolvla_ur5e |
|---|---|---|
| mujoco | 3.10.0 | 3.10.0 |
| dynamixel_sdk | ✗ | ✓ |
| pyserial | ✗ | 3.5 |
| ur_rtde | ✗ | ✓ |

### 9.2 网络与串口

```python
UR5E_IP        = "192.168.1.10"   # 可用环境变量 UR5E_IP 覆盖
PORT_DASHBOARD = 29999            # robotmode / safetymode / Remote Control
PORT_RTDE      = 30004            # RTDE 数据与控制
GRIPPER_PORT   = "/dev/dh_gripper" # udev 别名，FTDI SN AQ0296VJ
GELLO_PORT     = "/dev/gello"      # udev 别名，FTDI SN A50285BI
```

**必须用 udev 别名，不能用 `/dev/ttyUSB0`。** GELLO 适配器和 DH 夹爪都是
FTDI FT232R，`ttyUSB` 编号随插入顺序变，把夹爪命令发给 GELLO 电机总线
不会报错、只会静默失败。规则在 `/etc/udev/rules.d/99-robot-serial.rules`。
`gello_driver.py` 会优先用 `/dev/gello`，找不到才退回 `/dev/ttyUSB0`。

### 9.3 控制循环

```python
CONTROL_FREQUENCY     = 50.0    # Hz，受 GELLO 读取速度限制（见下）
SERVOJ_LOOKAHEAD_TIME = 0.1     # s
SERVOJ_GAIN           = 300.0
WATCHDOG_MIN_FREQUENCY = 10.0   # Hz，低于此值控制器自行停车
MOVEJ_SPEED           = 0.4     # rad/s，仅用于回 home
MOVEJ_ACCELERATION    = 0.8     # rad/s²
```

回 home 用 `moveJ`，**不用 `servoJ`**。`servoJ` 是流式接口，单帧大跳变
会直接触发保护性停机。

**为什么是 50 Hz 而不是 100 Hz**（2026-07-27 实测）：

GELLO 的 GroupSyncRead 单次耗时 19.0 ms（300 次读取：中位 19.0、最小 18.8、
最大 19.2 —— 是硬下限，不是抖动），上限 52.6 Hz。瓶颈是 FT232R 的
`latency_timer=16ms`，不是 1 Mbps 总线。控制环不能跑得比输入快：100 Hz 下
一半的帧会重复读到同一个值，限幅器先看到零速度、再看到双倍步长。

要回到 100 Hz，把适配器的 latency timer 降到 1 ms（需 root）：

```bash
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB1/latency_timer
```

或写进创建 `/dev/gello` 的那条 udev 规则里持久化：`ATTR{device/latency_timer}="1"`，
然后重跑 check_hardware 并把 `CONTROL_FREQUENCY` 改回 100。

安全滤波器已验证在 20-500 Hz 全范围通过（43 项 selftest 逐个频率跑过），
改 `CONTROL_FREQUENCY` 不需要重新调参。

### 9.4 安全限幅（保守起步，可调）

```python
MAX_JOINT_VELOCITY     = 0.5           # rad/s ≈ 29°/s
MAX_JOINT_ACCELERATION = 2.0           # rad/s² ≈ 115°/s²
JOINT_LIMIT_MARGIN     = radians(10)   # 比真实限位内缩 10°
JOINT_LIMITS_*         = ±170°         # = ±180° − margin
MAX_FRAME_JUMP         = radians(15)   # 单帧输入跳变上限
MAX_INPUT_VELOCITY     = 15° / 10ms    # = 1500°/s，跳变预算随帧间隔缩放
MAX_TRACKING_LAG       = radians(30)   # 输入领先机器人的上限，超出即脱离
STALE_INPUT_TIMEOUT    = 0.2           # s，输入失效多久后脱离
MIN_TCP_HEIGHT         = 0.03          # m，base 系，低于此高度否决下降
```

### 9.5 SafetyFilter 七级流水线

顺序执行，前级喂后级（`teleop/real/safety.py`）：

| 级 | 检查 | 越限动作 |
|---|---|---|
| 1 | NaN / None / 形状错 | 保持上一目标 |
| 2 | 输入单帧跳变 > 预算 | 保持上一目标 |
| 2b | 输入领先机器人 > MAX_TRACKING_LAG | **请求脱离** |
| 3 | 输入失效 > STALE_INPUT_TIMEOUT | **请求脱离** |
| 4 | 速度 > MAX_JOINT_VELOCITY | 限幅 |
| 5 | 加速度 > MAX_JOINT_ACCELERATION | 限幅 |
| 6 | 超出软限位 | 裁剪 |
| 7 | 预测 TCP 低于 MIN_TCP_HEIGHT | 否决，保持上一目标 |

**两个参考点必须分开**（这是曾经的真实 bug）：

- `prev_input` — 上一次被接受的 GELLO 读数。第 2 级对它比较，量的是**输入的不连续**。
- `prev_target` — 上一次发给机器人的值。第 4-6 级对它比较，量的是**机器人的运动**。

混用会导致：限幅本身让 target 落后 input，第 2 级把正常的快速动作误判成
坏包，保持、然后按 staleness 脱离 —— 操作员动得快一点就被踢掉。

**速度级必须带制动约束** `v ≤ sqrt(2·a·|error|)`。没有它，`error/dt` 相当于
增益 1/dt = 100 的 P 控制器：超调 → 有界减速 → 反向超调，永久极限环，
不会收敛。加上之后速度精确收敛到指令值（实测 lag 恒定，抖动 1.9e-10）。

### 9.6 三段式接入（真机比仿真更严）

| | 仿真 | 真机 |
|---|---|---|
| 对齐阈值 | 0.30 rad (17°) | `REAL_ENGAGE_THRESHOLD` = 10° |
| 斜坡时间 | 1.0 s | `REAL_ENGAGE_RAMP_TIME` = 2.0 s |
| 自动接入 | 是 | **否**（`REAL_ENGAGE_AUTO = False`） |
| 对齐基准 | `UR5E_HOME` | 机器人 `getActualQ()` 实测位姿 |

真机不自动接入：物理臂不能因为操作员恰好把 GELLO 举到 home 附近就开始动。
对齐基准是实测位姿而不是名义 home —— 按名义 home 对齐，接入瞬间就会命令
一个从实际位姿到假设位姿的跳变。

WAITING 阶段真机后端**什么都不发**（`RealBackend.hold()` 为空）：没有 servoJ
流时控制器自己锁住手臂。仿真后端相反，必须每帧重写 `data.ctrl = UR5E_HOME`。

### 9.7 DH AG-100 夹爪

Modbus-RTU，115200，slave 1，功能码 0x03 读 / 0x06 写，CRC-16 poly 0xA001
init 0xFFFF 小端。

```python
REG_INITIALIZE  = 0x0100   # 写 1 = 触发标定行程（手指会动）
REG_FORCE       = 0x0101   # 20-100
REG_POSITION    = 0x0103   # 0-1000
REG_SPEED       = 0x0104   # 1-100
REG_INIT_STATUS = 0x0200   # 1 = 已标定
REG_GRIP_STATUS = 0x0201   # 0 运动中 1 到位 2 夹住 3 掉落
REG_POSITION_FB = 0x0202
```

**方向相反，只在一处转换**（`DHGripper.ctrl_255_to_position`）：

| | 开 | 闭 |
|---|---|---|
| Robotiq 2F-85（仿真 ctrl） | 0 | 255 |
| DH AG-100（真机 position） | 1000 | 0 |

**2026-07-27 实测：寄存器地址正确。** 夹爪在 `/dev/dh_gripper` @ 115200、
slave 1 上应答，读到 `init_status=1`（已初始化）、`position=1000`（全开）、
`grip_status=1`。三个读寄存器都对得上，无需改地址。

写寄存器（位置/力/速度）尚未逐个验证 —— check_hardware 是只读的，不会下发
动作指令。首次遥操时先小幅试合，确认方向与量程。

### 9.8 仿真 ↔ 真机关节约定（已验证一致）

**2026-07-27 实测结论：MuJoCo menagerie 的 UR5e 关节零点与符号，与真实控制器
`getActualQ()` 完全一致。不需要任何 `SIM_TO_REAL_SIGN` / `SIM_TO_REAL_OFFSET`。**

实测 `q = [-90.68, -89.41, -90.50, -90.11, 90.00, -0.04]°` 时：

| 量 | x | y | z |
|----|---|---|---|
| MuJoCo 法兰（base_link 系） | -0.1398 | -0.4859 | +0.4886 |
| 解析 DH 正解（独立校验） | -0.1391 | -0.4859 | +0.4885 |
| RTDE `getActualTCPPose()` | -0.1417 | -0.4867 | +0.2026 |

横向（xy）误差 0.21 cm，残差 28.6 cm 全在工具轴方向 —— 这是示教器上配的
TCP 工具偏移（实测 286.0 mm），不是关节不匹配。

**两个 base 坐标系的坑**（曾导致误报 105 cm 偏差）：

- menagerie 的 `base` body = URDF 的 `base` 系（带 `quat="0 0 0 -1"`）
- RTDE `getActualTCPPose()` 报的是 `base_link` 系

两者恰好差绕 Z 的 180°（UR 自家的约定遗留）。所以完整的 world→base_link
旋转是 `base_rot @ Rz(180°)`，**不是 `base_rot` 本身**。少了这一步 x、y
会被静默镜像，比对结果偏 ~105 cm，看起来像关节符号错了。

`tcp_height_for_joints()` 只取 z，而 Rz(180°) 不改变 z，所以它两种写法结果
相同 —— 但注释里写明了原因，别把它"简化"成减法。

判据（`check_hardware.py` 第 4 项）：

- 差 < 2 cm → 约定一致且未配工具偏移
- 横向 < 2 cm 且总差 < 40 cm → 约定一致，残差是工具偏移
- 其余 → 去查示教器 TCP 配置；确实不匹配才改
  `SIM_TO_REAL_SIGN` / `SIM_TO_REAL_OFFSET`，
  **绝不改 `JOINT_OFFSETS`** —— 它和 `UR5E_HOME` 是配对的（见 §2）。

### 9.9 无硬件即可运行的测试

```bash
conda activate smolvla_ur5e              # 必须；run_tests 会先自检环境
python teleop/real/run_tests.py          # L0 门禁，跑真机前必须全绿
python -m teleop.real.check_hardware     # L1 只读体检，零运动
```

`run_tests.py` 覆盖 safety filter 43 项、夹爪离线 16 项、RealBackend 端到端
10 组、接入状态机 5 组、仿真回归（映射与原实现逐位一致）。用错解释器时它会
报"Wrong environment"并以 exit 2 退出，而不是把 ImportError 伪装成安全回归。

safety selftest 已验证与控制频率解耦：20 / 25 / 30 / 40 / 50 / 60 / 80 / 100 /
125 / 200 / 250 / 333 / 500 Hz 全部 43 项通过。

### 9.10 硬件体检基线（2026-07-27 全设备接入）

`python -m teleop.real.check_hardware` → 28 passed / 1 failed / 1 skipped：

| 组 | 结果 |
|----|------|
| [1] Python 环境 | 7/7 库就位（`smolvla_ur5e`） |
| [2] 网络 | `enp8s0 192.168.1.100/24`，UR5e 192.168.1.10 ping 0.24 ms，29999/30004 开放 |
| [3] 机器人状态 | UR5 sn=20225501648，固件 5.12.2.1101534，RUNNING / NORMAL |
| [4] 关节约定 | 一致，横向误差 0.21 cm（见 §9.8） |
| [5] GELLO | 7 个电机 ID [1-7] 全应答，100/100 读成功，53 Hz |
| [6] 夹爪 | 已初始化，位置 1000/1000（全开），三个读寄存器正常 |
| [7] D435i | USB 3（5000M）枚举到 Intel 8086:0b3a；`pyrealsense2` 未安装 → SKIP |

唯一阻塞项：示教器处于 **Local** 模式，需右上角切到 **Remote Control**。
D435i 不在遥操控制链路上，SKIP 不阻塞遥操，只影响录制。

### 9.11 RTDE watchdog 与 WAITING 阶段（2026-07-27 实测定位）

首次真机切入的症状：切入成功、滤波器正常出目标、`frames=1187`，但
`servo=0 REJECTED=1187` —— 手臂一动不动。

根因是 watchdog 与"WAITING 阶段什么都不发"的设计直接冲突。`setWatchdog()`
在 `connect()` 时注册，其文档化的饥饿动作是 **shutdown the control**，
不是报警：

| 探针 | watchdog | 静默间隔 | `isProgramRunning` | servoJ |
|------|----------|----------|--------------------|--------|
| A | 无 | 0 | True | 25/25 接受 |
| B | 10 Hz | 0 | True | 25/25 接受 |
| C | 10 Hz | 12 s | **False** | **0/30 接受** |

C 组复现了故障。10 Hz 意味着容错只有 0.1 s，而 WAITING 阶段通常持续几十秒。
副作用：脚本关停本身会触发 PROTECTIVE_STOP，所以症状会以"莫名的保护性停止
（C207A0 现场总线）"形式二次出现 —— 那个报错一直是本问题的表象。

第一版修复只加了 `keep_alive()`（`kickWatchdog()`），**不够**：下一次运行得到
`kick=1477` 却仍然 `isProgramRunning=False`、`REJECTED=529`。两个方向的实测
排除了显而易见的解释：

| 假设 | 实测 | 结论 |
|------|------|------|
| 主循环超时 | 单帧 19.19 ms（GELLO 读 19.00 + `mj_step` 0.19 + FK 0.00），预算 20 ms，容错 100 ms | 不是 |
| `kickWatchdog` 无效 | 独立探针 30 s / 1494 次踢狗 → 存活，servoJ 5/5 接受，位移 0.0023° | 不是 |

真正的根因在**踢狗开始之前**。启动顺序是 `connect_backend()` → `connect_gello()`
→ viewer，而 watchdog 在第一步就开始计时：

| GELLO 初始化步骤 | 实测耗时 |
|------------------|----------|
| `connect` | 3.7 ms |
| `scan_bus` | 282.2 ms |
| `torque_disable` | 101.1 ms |
| **合计** | **387.0 ms** ≈ 容错的 4 倍 |

脚本在操作者按 SPACE 之前就死了；之后 1477 次踢狗全是对一个已退出的脚本踢的，
所以计数照涨而 `isProgramRunning` 始终 False。

**完整修复（三处，缺一不可）**：

1. `setWatchdog` 移出 `connect()` → `UR5eRTDE.arm_watchdog()`，由
   `backend.start_loop()` 在循环第一次迭代前调用。
2. `RealBackend.hold()` 每帧 `keep_alive()`。踢狗不携带目标，保活但不可能移动
   机器人 —— 这是 WAITING 阶段唯一允许发出的 RTDE 指令。
3. `servo_joints` 捕获 `servoJ` 返回值并计数；状态行加 `servo=` / `REJECTED=`
   / `kick=`；循环超帧单独计数上报。

ur_rtde 文档建议"构造后立即 `setWatchdog`"。在它的饥饿动作是关停脚本的前提下
这个建议有害，不要照做。

**诊断指纹**：

| 状态行 | 含义 |
|--------|------|
| `kick=0` + `REJECTED>0` | 从未武装，或 `_watchdog_armed` 没置上 |
| `kick` 大 + `REJECTED` 大 + `isProgramRunning=False` | 武装过早，脚本在踢狗开始前已死 |
| `servo≈frames`，无 `REJECTED` | 正常 |

`REJECTED` 的首次打印会直接报告 `isProgramRunning` 和踢狗计数。
