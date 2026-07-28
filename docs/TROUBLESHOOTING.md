# GELLO → UR5e Teleop — 问题与解决记录

> **环境**: GELLO (Dynamixel ×6, Protocol 2.0) → MuJoCo UR5e
> 硬件配置参数见 `TECHNICAL_REFERENCE.md §2`

---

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

**现象**: UR5E_HOME 从 UR5e 模型 keyframe 取值（`[-90, -90, 90, -90, -90, 0]°`），但这不对应 GELLO 物理零位，对齐显示 J2/J4 差 180°。

**原因**: 模型默认 keyframe 是 UR5e 的标准 home，不是通过 JOINT_OFFSETS 反算的位姿。offset 是正确的，但 home 位需要和 offset 一起配合定义。

**解决**: 将 GELLO 物理零位读数通过 JOINT_OFFSETS 映射后的 UR5e 位置设为 UR5E_HOME：

```python
UR5E_HOME = np.array([-π/2, -π/2, -π/2, -π/2, π/2, 0.0])
```

详细映射关系见 `TECHNICAL_REFERENCE.md §2.3`。

---

## 问题 6: UR5e 等待阶段漂移

**现象**: 等待对齐时 UR5e 不在 home 位保持，发生漂移。

**原因**: 等待阶段未设置 `data.ctrl`，MuJoCo position actuator 默认 ctrl=0 导致关节向 0 位移动。

**解决**: 在 `not engaged` 分支显式设置 `data.ctrl = UR5E_HOME`，每帧锁定。

---

## 问题 7: 真机切入成功，仿真在动，但机械臂一动不动

**现象**: `--target mirror` 切入成功，滤波器统计正常（`frames=529 invalid=0 jump=0`），
但 `servo=0 REJECTED=529`。夹爪两边都能动。

**排查中的三个误导**:

1. **"夹爪能动说明遥操在跑"** — 不成立。WAITING 阶段照样发夹爪指令，只有手臂被按住。
2. **"仿真动了说明数据链路是通的"** — 不成立。mirror 把 `filter.prev_target` 喂给
   MuJoCo，所以只要滤波器正常出目标仿真就动，哪怕一条命令都没到控制器。
3. **`servoJ` 的返回值原本被丢弃** — 控制器拒绝和成功在输出上完全一样。

**原因**: RTDE watchdog 饥饿。`setWatchdog()` 的饥饿动作是 **关停控制脚本**
（不是报警），而它原本注册在 `connect()` 里，之后还要走 GELLO 初始化：

| 步骤 | 实测耗时 |
|------|----------|
| `GelloArm.connect` | 3.7 ms |
| `scan_bus` | 282.2 ms |
| `torque_disable` | 101.1 ms |
| **合计** | **387.0 ms** |

容错只有 1/10 Hz = 100 ms。脚本在操作者按 SPACE 之前就已经被关停，之后所有
servoJ 全被拒。副作用：脚本关停本身会触发 PROTECTIVE_STOP，所以这个故障会以
"莫名的保护性停止（C207A0）"形式二次出现 —— 那个"现场总线"报错一直是这件事的
表象，不是独立故障。

**解决**（三处，缺一不可）:

1. `setWatchdog` 移出 `connect()`，改由 `UR5eRTDE.arm_watchdog()` 在
   `backend.start_loop()` 里调用 —— GELLO 初始化和 viewer 启动都完成之后。
2. `RealBackend.hold()` 每帧调 `keep_alive()`（`kickWatchdog()`）。踢狗
   **不携带目标**，所以保活但不可能移动机器人。WAITING 阶段"什么都不发"是错的。
3. `servo_joints` 捕获 `servoJ` 的返回值并计数，状态行加 `servo=` / `REJECTED=`
   / `kick=`。

**注意**: ur_rtde 文档建议"构造后立即 setWatchdog"。在它的饥饿动作是关停脚本的
前提下这个建议有害，别照做。

**指纹**: `kick=0` + 非零 `REJECTED=` → 从未武装或武装失败。
`kick` 很大 + `REJECTED` 很大 + `isProgramRunning=False` → 武装过早，脚本
在踢狗开始前就死了。

由 `test_backends.py` 的 [7b]/[8]/[8b] 守住。详见 TECHNICAL_REFERENCE §9.11。

---

## 常见问题 (FAQ)

**Q: UR5e 不响应/掉下来了？**
A: 确认 GELLO 没连接时程序自动锁住 home 位。如果连接了 GELLO，检查连接状态。

**Q: 视角回不到正常位置？**
A: 双击地面或按 `Backspace` 重置模拟。

**Q: 夹爪不显示？**
A: 确认 XML include 路径正确。场景文件在 `scenes/`，模型在 `models/`，需从项目根目录运行。
