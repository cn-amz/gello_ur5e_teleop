# GELLO → UR5e Teleop — 问题与解决记录

## 环境

- **GELLO**: Dynamixel 电机 ×6（XD330/XL330），Protocol 2.0，57600 bps
- **UR5e**: mujoco_menagerie 模型，MuJoCo 3.10.0
- **驱动**: Dynamixel SDK Python 4.0.5
- **运行**: `conda activate smolvla_ur5e`

## 硬件配置

| 参数 | 值 |
|------|-----|
| 电机 ID | [1, 2, 3, 4, 5, 6] |
| 波特率 | 57600 |
| 协议 | 2.0 |
| 分辨率 | 4096 tick/rev |
| 模式 | 4 (Extended Position) |
| JOINT_DIRECTIONS | [1, 1, -1, 1, -1, 1] |

## 关节零位校准

GELLO 零位读数 → UR5e home 位的映射：

| 关节 | GELLO 零位 (°) | Direction | JOINT_OFFSET |
|------|---------------|-----------|-------------|
| J0 | ~96° | 1 | -π (-180°) |
| J1 | ~-89° | 1 | 0 |
| J2 | ~-84° | **-1** | -π (-180°) |
| J3 | ~-3° | 1 | -π/2 (-90°) |
| J4 | ~-88° | **-1** | -π (-180°) |
| J5 | ~92° | 1 | -π/2 (-90°) |

映射公式: `UR5e_target = GELLO_angle * JOINT_SCALE + JOINT_OFFSET`

## 问题 1: J2/J3 旋转方向反了

**现象**: GELLO 顺时针转，UR5e 逆时针转；反之亦然。

**原因**: JOINT_DIRECTIONS 配置错误。

**解决**: 在 `gello_driver.py` 的 JOINT_DIRECTIONS 中翻转对应关节:
- J2: 1 → **-1**
- J3: -1 → **1**（后确认 J3 方向是对的，最终版 J3=1）

**最终 JOINT_DIRECTIONS**: `[1, 1, -1, 1, -1, 1]`

---

## 问题 2: J5 启动时顺时针旋转 360°

**现象**: 遥操切入时 J5（wrist_3）绕一整圈才到达目标位置。

**原因**: `map_joints()` 中角度未做最短路径展开。GELLO 读数靠近 ±180° 边界时，映射后的 UR5e 角度可能比当前位置大 2π，位置控制器会绕远路。

**解决**: 在 `map_joints()` 中增加角度展开逻辑——每帧计算 raw target 与上一帧 target 的差值，取最短弧 (arctan2(sin, cos)) 叠加，确保每帧目标位置在上次位置的 ±π 以内。

```python
# Unwrap each joint to shortest path from previous
for i in range(6):
    diff = raw[i] - self.prev_angles[i]
    unwrapped[i] = self.prev_angles[i] + np.arctan2(np.sin(diff), np.cos(diff))
```

---

## 问题 3: 遥操有明显延迟

**现象**: GELLO 运动后 UR5e 有明显滞后（~80-100ms）。

**排查结果**:
| 延迟来源 | 耗时 | 占比 |
|----------|------|------|
| Dynamixel 串口读取（57600 bps） | ~32ms | **主要瓶颈** |
| SMOOTH_ALPHA=0.15 滤波滞后 | ~15-25ms | 次要 |
| GroupSyncRead 重复创建 | ~1ms | 可忽略 |

**解决**:
1. **复用 GroupSyncRead** — `read_positions_raw()` 不每次 new，改为 clearParam + addParam
2. **降低 SMOOTH_ALPHA** — 从 0.15 降到 0.03（等效 ~0.5ms 滞后）
3. **建议提升波特率** — Dynamixel Wizard 中把所有电机波特率改为 1Mbps，`gello_driver.py` 中 `BAUDRATE=1000000`，读取时间可从 32ms 降到 ~2ms

---

## 问题 4: GELLO 无力矩，启动时 UR5e 跳变

**现象**: GELLO 电机不供电时处于散落状态，一启动遥操 UR5e 突然跳到 GELLO 位置，可能发生碰撞。

**解决**: 实现**安全对齐机制**:
- **Phase 0 (WAITING)**: UR5e 锁定在 home 位（ctrl 每帧设为 home 值），终端显示各关节偏差
- **Phase 1 (RAMPING)**: 对齐后（或按空格）进入 1 秒余弦缓入过渡
- **Phase 2 (TELEOP)**: 正常遥操

对齐触发条件:
- 自动：全部 6 个关节偏差 < ENGAGE_THRESHOLD (0.30 rad ≈ 17°)
- 手动：在 MuJoCo 窗口按 **SPACE** 键强制切入

---

## 问题 5: MuJoCo UR5e 初始位置与物理 GELLO 零位不匹配

**现象**: UR5E_HOME 从 UR5e 模型 keyframe 取值 (`[-90, -90, 90, -90, -90, 0]°`)，但这不对应 GELLO 物理零位，对齐显示 J2/J4 差 180°。

**原因**: 模型默认 keyframe 是 UR5e 的标准 home，不是通过 JOINT_OFFSETS 反算的位姿。offset 是正确的，但 home 位需要和 offset 一起配合定义。

**解决**: 将 GELLO 物理零位读数通过 JOINT_OFFSETS 映射后的 UR5e 位置设为 UR5E_HOME。用户的 JOINT_OFFSETS (J2=-π, J4=-π) 将 GELLO `[85.3, -94.4, 93.6, -2.9, -90.3, 88.6]°` 映射为 UR5e `[-π/2, -π/2, -π/2, -π/2, π/2, 0]`，即:
```python
UR5E_HOME = np.array([-π/2, -π/2, -π/2, -π/2, π/2, 0.0])
```

---

## 问题 6: UR5e 等待阶段漂移

**现象**: 等待对齐时 UR5e 不在 home 位保持，发生漂移。

**原因**: 等待阶段未设置 `data.ctrl`，MuJoCo position actuator 默认 ctrl=0 导致关节向 0 位移动。

**解决**: 在 `not engaged` 分支显式设置 `data.ctrl = UR5E_HOME`，每帧锁定。

---

## 文件结构

```
gello_teleop/
├── gello_driver.py          # Dynamixel 电机驱动
├── gello_teleop.py          # 主遥操程序
├── scene_ur5e_gripper.xml   # MuJoCo 场景 (UR5e)
├── assets -> ../code/mujoco_menagerie/universal_robots_ur5e/assets/
├── TROUBLESHOOTING.md       # 本文件
└── README.md
```

## 常用操作

### 重新校准零位
1. 手动把 GELLO 摆到期望零位
2. `python gello_driver.py` 读取六关节角度
3. 反算 JOINT_OFFSETS: `offset = UR5E_HOME_target - GELLO_reading`
4. 取整到 π/2 的倍数
5. 更新 UR5E_HOME 为映射后的值

### 添加 Robotiq 2F-85 夹爪
- 夹爪应通过 weld 约束连接到 `wrist_3_link` 上的 `attachment_site`
- 所有 body/joint 名需加 `gripper_` 前缀避免与 UR5e 的 `base` body 冲突
- mesh 文件从 `robotiq_2f85/meshes/` 软链接到 `gello_teleop/assets/`
- 肌腱执行器 `fingers_actuator` ctrlrange="0 255"，通过 G 键切换开合
