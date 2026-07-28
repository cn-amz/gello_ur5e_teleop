# GELLO → UR5e 真机迁移交接文档

> **日期**: 2026-07-27
> **环境**: conda `smolvla_ur5e`（真机必须，`ur_rtde` / `pyserial` 只装在这里）
> **状态**: 真机遥操已跑通 —— GELLO 驱动 UR5e，仿真同步预览，夹爪跟随 J6
> **前一份**: `HANDOVER.md`（仿真 pick-and-place，仍然有效，本文不重复）

---

## 1. 这次做完了什么

把仿真专用的遥操程序改成一套代码三个后端，真机首次跑通。

| 目标 | 行为 |
|------|------|
| `--target sim` | 纯 MuJoCo。**行为与迁移前逐位一致**，由 `test_sim_regression` 守住 |
| `--target real` | 只驱动真机，无可视化 |
| `--target mirror` | 真机 + 仿真预览。**推荐的真机模式** |

MuJoCo 被藏在 `SimBackend` / `RealBackend` / `MirrorBackend` 后面。标定、三段式
切入、角度解缠只有一份实现，三个后端共用。

同时接入了真机 DH AG-100 夹爪（`/dev/dh_gripper`，Modbus-RTU，GELLO J6 → 位置）。

---

## 2. 硬件基线（2026-07-27 实测）

| 设备 | 实测值 |
|------|--------|
| UR5e | sn=20225501648，PolyScope 5.12.2.1101534 |
| 网络 | `enp8s0 192.168.1.100/24`，机器人 **192.168.1.10**，ping 0.24 ms |
| 关节零位 | `[-90.68, -89.40, -90.50, -90.12, 90.00, -0.04]°` |
| TCP | `[-0.1417, -0.4867, 0.2025]`，示教器上有 286.0 mm 工具偏移 |
| GELLO | 7 个电机 ID [1-7]，单次读 **19.0 ms** → 52.6 Hz |
| 夹爪 | `init_status=1`，`position=1000`（全开），读寄存器已验证 |
| D435i | USB 3（5000M），`8086:0b3a`；`pyrealsense2` 未装 → 只影响录制 |

**机器人 IP 是 192.168.1.10**，不是 .101（配置在 `config.UR5E_IP`，可用环境变量
`UR5E_IP` 覆盖）。写错会得到 `Connection refused`，而 .101 恰好 ping 得通（本机
网段内），很容易误判成"机器人在但 RTDE 挂了"。

---

## 3. 两个已解决的关键疑问

### 3.1 仿真 ↔ 真机关节约定：**一致，无需转换**

这是整个迁移最大的未知。结论是 `SIM_TO_REAL_SIGN = ones(6)`、
`SIM_TO_REAL_OFFSET = zeros(6)`，不需要任何符号或偏置修正。

过程中 `check_hardware` 曾报出 105 cm 的位置不匹配并"指认"用户的关节符号错了 ——
那是**我的坐标变换 bug**：menagerie 的 `base` body 是 URDF `base` 帧，而 RTDE 的
`getActualTCPPose()` 报的是 `base_link`，两者差恰好绕 Z 轴 180°。用独立的解析
DH FK 做仲裁后（修正后与 MuJoCo 吻合到 0.9 mm）定位并修掉。

**教训**: UR 有两个"base"帧。完整变换是 `base_rot @ Rz(180°)`，不是 `base_rot`。
高度单独看时 Rz(180°) 不影响 z，所以 `tcp_height_for_joints` 两种写法都对 —— 别
因此以为变换可以简化。

### 3.2 标定：**无需改动**

用户提供的 GELLO 零位读数 `[84.8, 174.3, -87.5, 178.9, -90.3, 88.1, 28.0]` 反算出
的 offset 与当前 `JOINT_OFFSETS` 最大差 5.7°（J1），J0 差 5.2°。标定是好的。

之前观察到的 J0 −22.9° 偏差是**手的位置**，不是标定误差。

---

## 4. 真机跑不动的那次故障（最花时间的部分）

症状：切入成功、滤波器统计全正常、仿真在动、夹爪两边都能动，**但机械臂一动不动**。

完整记录见 `TROUBLESHOOTING.md` 问题 7 和 `TECHNICAL_REFERENCE.md` §9.11。
这里只留下一次踩过的坑，因为它们会重复出现：

### 三个会误导人的表象

1. **夹爪能动 ≠ 遥操在跑。** WAITING 阶段照样发夹爪指令，只有手臂被按住。
2. **仿真动了 ≠ 链路通。** mirror 把 `filter.prev_target` 喂给 MuJoCo，所以只要
   滤波器正常出目标仿真就动，哪怕一条命令都没到控制器。
3. **`frames=0` 和 `servo=0` 是不同的故障。** 前者是从未切入，后者是切入了但命令
   没被接受。

### 根因：RTDE watchdog 饥饿，且武装过早

`setWatchdog()` 的饥饿动作是 **关停控制脚本**，不是报警。原来它注册在
`connect()` 里，之后还要走 387 ms 的 GELLO 初始化（`scan_bus` 282 + `torque_disable`
101），而容错只有 100 ms —— 脚本在操作者按 SPACE 之前就死了。

副作用：脚本关停本身会触发 PROTECTIVE_STOP。之前那个查了很久的 **C207A0"现场总线
输入断开"一直是这个问题的表象**，不是独立故障。

修复三处：`arm_watchdog()` 改由 `backend.start_loop()` 在循环前调用；
`hold()` 每帧 `keep_alive()`；`servoJ` 返回值计数并上报。

### 诊断指纹（记住这张表）

| 状态行 | 含义 |
|--------|------|
| `frames=0` | 从未切入。检查对齐（真机窗口 10°）和窗口焦点 |
| `kick=0` + `REJECTED>0` | watchdog 从未武装 |
| `kick` 大 + `REJECTED` 大 | 武装过早，脚本在踢狗开始前已死 |
| `servo≈frames`，无 `REJECTED` | 正常 |

---

## 5. 不可协商的规则

完整 16 条在 `.agents/gello-teleop.md`。最容易被"顺手优化"掉的几条：

1. **`JOINT_OFFSETS` 不得在没有用户提供的 GELLO 零位读数时修改。** offset 和
   `UR5E_HOME` 是配对的，单改一边就全错。
2. **`UR5E_HOME` 和 UR5e base 朝向不可改动。**
3. **约定不匹配放进 `SIM_TO_REAL_SIGN` / `SIM_TO_REAL_OFFSET`，永远不动
   `JOINT_OFFSETS`。**
4. **仿真的 WAITING 必须每帧写 `data.ctrl = UR5E_HOME`**（position actuator 会
   垮）；**真机的 `hold()` 不得发任何运动指令** —— 方向相反，别混。
5. **但真机 `hold()` 必须调 `keep_alive()`。** "什么都不发"会杀掉控制脚本。踢狗
   不携带目标，所以保活而不可能移动机器人 —— 别"简化"成一条发往实测位姿的 servoJ。
6. **绝不绕过 `SafetyFilter`；绝不 servoJ 回 home（用 `moveJ`）；每条退出路径都要
   `servoStop` 然后 `stopScript`。**
7. **`check_hardware.py` 必须保持只读**（只用 `RTDEReceiveInterface`，夹爪
   `connect(initialize=False)`）。硬件缺失报 SKIP，**永远不报 PASS**。
8. **ur_rtde 文档建议"构造后立即 setWatchdog"—— 不要照做。** 在它的饥饿动作是
   关停脚本的前提下，这个建议有害。

---

## 6. 迁移中修掉的真实缺陷

不是重构副产品，都会在真机上咬人：

| 缺陷 | 后果 |
|------|------|
| 关节限位用 `np.allclose` 判断是否 clip | `rtol` 是**相对**的，在 ±170°（2.967 rad）附近容忍 ~3e-5 rad 越界，恰好在最要命的地方跳过了限幅。改成无条件赋值 |
| `MAX_INPUT_VELOCITY = MAX_FRAME_JUMP / CONTROL_DT` | 把控制率降到 50 Hz 时**静默地把坏包阈值也砍半**。改成绝对常量 `radians(750)` |
| `servo_joints` 丢弃 `servoJ` 返回值 | 被拒和成功在输出上完全一样 |
| `check_hardware` [4] 用 `base_rot.T` | 误报 105 cm 不匹配，并"指认"用户的关节符号错 |
| GELLO 读失败时静默丢弃 engage 按键 | 屏幕上和"没按键"完全一样 |
| 自检用固定帧数/固定步长 | 换控制率就假失败。改成按时长和 config 值表达，20–500 Hz 全过 |

`CONTROL_FREQUENCY` 从 100 降到 **50 Hz**，因为 GELLO 单次读实测 19.0 ms。
根治办法是 FTDI 的 `latency_timer`（默认 16 ms）：

```bash
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB1/latency_timer
# 永久：udev 规则加 ATTR{device/latency_timer}="1"
```

改完可以把控制率提回去。**这条需要 sudo，由用户自己执行。**

---

## 7. 遗留事项

| 项 | 说明 |
|----|------|
| 夹爪**写**寄存器未验证 | `check_hardware` 是只读的，从未命令夹爪运动。位置/力/速度写寄存器还没做过隔离验证 |
| `latency_timer` 未设置 | 设了之后可以把 `CONTROL_FREQUENCY` 提回 100 Hz |
| `pyrealsense2` 未安装 | 与遥操无关，录制才需要 |
| C207A0 的处置未记录 | 用户在示教器上清除过一次，方法没回报。**现在看很可能根本不需要单独处理** —— 它是 watchdog 关停脚本的表象 |

---

## 8. 下次上手的最短路径

```bash
conda activate smolvla_ur5e
cd ~/CodeSpcae/gello_teleop

python teleop/real/run_tests.py            # L0 无硬件门禁，必须全绿
python -m teleop.real.check_hardware       # L1 只读体检，零运动
python teleop/gello_teleop.py --target mirror --dry-run   # L2 全链路空跑
python teleop/gello_teleop.py --target mirror             # L3 真机
```

L3 启动时确认 `[UR5e] Watchdog armed @ 10 Hz` 出现在 GELLO 连接**之后** —— 顺序
反了就是故障 4 复发。

切入：把 GELLO 摆到与机械臂当前位姿一致（≈ `-90,-90,-90,-90,90,0`），等
`[Waiting]` 行的 `max=` 降到 **10° 以内**，**点一下 MuJoCo 窗口让它获得焦点**，
按 SPACE。真机 `REAL_ENGAGE_AUTO = False`，绝不自动启动。

退出时看统计行：`servo=` 应与 `frames=` 接近，不出现 `REJECTED`。

其余运行细节见 `OPERATION.md`。
