# 操作指南

## 启动

```bash
cd /home/kaly-guo/CodeSpcae/gello_teleop
conda activate mujoco_ur5_py312

# 传统规控（无硬件需求）
python planning/pick_place_controller.py           # 交互模式，按 R 启动
python planning/pick_place_controller.py --auto    # 自动循环
python planning/pick_place_controller.py --record  # 录制示教数据

# 手柄遥操（无硬件需求）
python teleop/gamepad_teleop.py

# GELLO 遥操（需要 GELLO 物理臂 + dynamixel_sdk）
conda activate smolvla_ur5e
python teleop/gello_teleop.py
python teleop/pick_place_teleop.py

# AG95 几何安装检查（纯 MuJoCo，不连接 GELLO、RTDE、相机或夹爪）
python teleop/view_ag95_geometry.py
```

> 无 GELLO 硬件时自动进入纯仿真模式，UR5e 锁定在 home 位。

### AG95 几何安装检查

`python teleop/view_ag95_geometry.py` 使用与 `gello_teleop.py` 相同的
UR5e home 位，打开独立的 **UR5e + AG95 + D435i** MuJoCo 查看器。它不会发送
任何真机指令；`attachment_site`（法兰参考）、左右指尖参考点和 `ag95_pinch`
都会显示坐标轴。

当前采用“几何默认安装”：`flange_T_ag95_base` 为**单位变换**，即 AG95 的
`gripper_base_link` 与法兰参考坐标系重合。终端会输出
`attachment_site_T_ag95_pinch` 与距离；当前 AG95 URDF 零关节张开姿态的几何值为
约 **184.14 mm**。这不是示教器的 TCP 设置，也不会把该值写入示教器。

等获得真实 AG95 支架的固定安装外参后，再修改
`teleop/ag95_geometry.py` 的 `DEFAULT_FLANGE_T_AG95_BASE` 并重新运行本查看器
复核；原有 2F-85 遥操场景与夹爪控制不受影响。

### 默认 AG95 仿真与 D435i 标定位姿

`gello_teleop.py`、手柄遥操、Pick&Place 遥操、规控 Pick&Place 与 Gym 环境的
默认仿真现均使用 AG95；保留原来的 0=张开、255=闭合夹爪输入，故 GELLO J6 和
手柄操作方式不变。腕部 D435i 保持旧 MuJoCo 图像坐标约定，同时通过固定
`Ry(π)` 坐标转换对齐 Park 法 `flange_T_d435i`；因此转换后的仿真 OpenCV 光学系
与实机标定光学系重合。详见 `docs/D435I_FRAME_TRACE.md`。

2F-85 没有删除。如需打开旧模型，显式加载
`scenes/scene_ur5e_2f85.xml` 或 `scenes/scene_desktop_pick_place_2f85.xml`；
这些文件保留原始 2F-85 场景内容，不是默认入口。

---

## 真实 UR5e 硬件

真机用 **`smolvla_ur5e`** 环境（`mujoco_ur5_py312` 没有 `ur_rtde` /
`dynamixel_sdk` / `pyserial`）。

### 开机前检查表

按顺序，任何一步不过就不要往下走：

1. **示教器**：机器人上电、松刹车（Initialize → Start），
   `safetymode` 显示 Normal，右上角下拉 **Local → Remote Control**。
   不切 Remote Control，RTDE 连不上控制。
2. **网线**：主机网卡与机器人同网段（机器人 `192.168.1.10`）。
   注意 `硬件清单.md` 里写的网卡名可能已过时，用 `ip -brief addr` 确认实际网卡。
3. **急停在手边。** 第一次跑真机时手放在急停上。
4. **GELLO**：插上，确认 `/dev/gello` 存在。
5. **夹爪**（可选）：插上，确认 `/dev/dh_gripper` 存在；不用就加 `--no-gripper`。

### 启动流程

```bash
conda activate smolvla_ur5e
cd /home/kaly-guo/CodeSpcae/gello_teleop

# L0：无硬件测试门禁，必须全绿
python teleop/real/run_tests.py

# L1：只读体检，零运动。检查网络、robotmode、safetymode、
#     Remote Control、GELLO 读取速率、夹爪总线、仿真↔真机关节约定
python -m teleop.real.check_hardware

# L2：全链路空跑 —— 连接、读状态、每帧过滤波器，但不发任何运动指令
python teleop/gello_teleop.py --target mirror --dry-run

# L3：真机 + 仿真预览（推荐的真机模式）
python teleop/gello_teleop.py --target mirror

# L3 + 双相机预览：腕部 D435i + 外置 RGB 在一个独立 OpenCV 窗口显示
python teleop/gello_teleop.py --target mirror --camera-preview

# L3 + 双相机 + 录制：采集 RGB-D + 状态数据到 /media/kaly-guo/gello_data/<task>/session_*/
python teleop/gello_teleop.py --target mirror \
    --record-dir /media/kaly-guo/gello_data \
    --camera-preview \
    --task pick_banana

# 如果外置相机路径不是默认的 by-id 设备，显式指定：
python teleop/gello_teleop.py --target mirror --camera-preview \
    --external-camera /dev/v4l/by-id/usb-...-video-index0

# 其他选项
python teleop/gello_teleop.py --target real          # 真机，无窗口
python teleop/gello_teleop.py --target mirror --no-gripper
python teleop/gello_teleop.py --target real --robot-ip 192.168.1.105
```

推荐 `--target mirror` 而不是 `--target real`：仿真里跑的是**滤波后实际发给
servoJ 的目标**，MuJoCo 手臂和物理手臂不一致就说明真出了问题（关节约定不
匹配、保护性停机、机器人跟不上），而不是渲染差异。

### 接入与脱离

真机**不会自动接入**。流程是：

1. 程序进入 WAITING，终端持续打印 GELLO 与机器人实测位姿的每关节偏差。
   此时真机后端**什么都不发**，手臂由控制器自己锁住。
2. 把 GELLO 摆到与机器人当前位姿一致（每个关节都要在 10° 内）。
3. 按 **SPACE**（`--target real` 无窗口，敲 **Enter**）接入。
   没对齐时按了也会被拒绝，终端会告诉你差多少。
4. 2 秒余弦斜坡从实测位姿过渡到 GELLO 位姿，然后进入全跟踪。
5. **ESC**（无窗口模式敲 `x` + Enter）随时脱离，手臂停住，可以重新摆 GELLO。

使用 `--record-dir` 时必须给出 `--task`；任务名只允许小写英文、数字和下划线，且必须
以英文开头，例如 `pick_banana`。相机和可选预览会在 WAITING 阶段就绪，但不会创建
`/media/kaly-guo/gello_data/pick_banana/session_*` 或写入数据。只有第 3 步成功接入后才会创建 session 并开始
记录；未接入、对齐被拒绝或录制初始化失败均不会留下空会话。`Ctrl+C` 结束当前示范并写入
`summary.json`。

以下情况会自动脱离并停车，终端会说明原因：

| 原因 | 处理 |
|---|---|
| GELLO 输入失效 > 0.2 s | 检查 USB 连接与总线，重新对齐后接入 |
| 输入领先机器人 > 30° | GELLO 动得太快，慢一点 |
| 某关节到软限位 | GELLO 摆超出机器人可达范围了 |
| 保护性停机 / safetymode 异常 | 示教器上清除，再重新接入 |

单帧坏包（跳变 > 15°）只会保持上一目标，不脱离 —— 掉一两个 Dynamixel 包
不该踢掉整个会话。

### 真机限幅

保守起步，全部在 `teleop/real/config.py` 里可调：

| 参数 | 值 |
|---|---|
| 关节速度 | 0.5 rad/s ≈ 29°/s |
| 关节加速度 | 2.0 rad/s² ≈ 115°/s² |
| 软限位 | 比真实限位内缩 10°（±170°） |
| TCP 下限 | base 系 z ≥ 3 cm |
| 控制频率 | 100 Hz |

调完限幅重跑 `python teleop/real/run_tests.py` 确认滤波器仍然收敛。

---

## Keyboard Controls

### PickPlaceController

| 键 | 功能 |
|---|------|
| R / Enter | 启动一个 pick-and-place 周期 |
| A | 切换自动循环模式 |
| C | 切换相机（Free / D435i / Overview） |
| D | 切换示教录制开关 |
| ESC | 退出 |

### GELLO Teleop (gello_teleop.py)

| 键 | 功能 |
|---|------|
| SPACE | 进入遥操（真机模式下未对齐会被拒绝） |
| ESC / X | 脱离遥操，手臂停住 |
| G | 切换夹爪开/关（GELLO J6 在控时无效，用扳机） |
| C | 切换 D435i 腕部相机 / 自由视角 |
| Ctrl+C | 退出 |

`--target real` 没有窗口，用终端输入：

| 输入 | 功能 |
|---|------|
| Enter | 进入遥操 |
| `x` + Enter | 脱离 |
| `q` + Enter | 退出 |

### Pick-and-Place Teleop (pick_place_teleop.py)

| 键 | 功能 |
|---|------|
| R | 随机化物体位置 |
| T | 将选中物体传送到夹爪下方 |
| 1-2 | 选择目标物体 |
| B | 切换自动抓取模式 |
| P | 打印状态 |
| H | 复位到 HOME |
| SPACE | 强制进入遥操 |
| G | 切换夹爪 |
| C | 切换相机 |

### Gamepad Teleop

| 手柄 | 功能 |
|------|------|
| 右摇杆 X/Y | EE 线速度 (工具坐标系 X/Y) |
| 方向键 上/下 | EE 线速度 Z (工具坐标系) |
| 左摇杆 X/Y | EE 角速度 (roll/pitch) |
| L2 / R2 | EE 角速度 (yaw) |
| A | 切换遥操启用/禁用 |
| B | 切换夹爪开/关 |
| C | 切换 D435i 相机/自由视角 |
| Ctrl+C | 退出 |

---

## 鼠标操作（MuJoCo Viewer）

| 操作 | 效果 |
|------|------|
| 右键拖动 | 旋转视角 |
| 中键拖动 | 平移视角 |
| 滚轮 | 缩放 |
| 双击模型 | 跟踪该物体（镜头跟随） |
| Ctrl+右键拖动 | 以选中物体为中心旋转 |
| 左键双击地面 | 取消跟踪，恢复自由视角 |

---

## MuJoCo 原生快捷键

| 快捷键 | 功能 |
|--------|------|
| Tab | 切换右侧 UI 面板 开/关 |
| F1 | 显示/隐藏 帮助文本 |
| F2 | 切换 线框/实体 渲染 |
| Space | 暂停/继续 物理模拟 |
| Backspace | 重置模拟 |
| . | 单步模拟（暂停时） |
| [ / ] | 减慢/加快 模拟速度 |
| ; | 切换 透视/正交 投影 |

---

## MuJoCo UI 面板

启动后右侧可折叠面板（Tab 切换）：

| 面板 | 内容 |
|------|------|
| Info | FPS、仿真时间、内存占用 |
| Solver | 约束求解器迭代数、残差 |
| Actuator | 各关节力矩、控制信号 |
| Joint | 各关节位置、速度 |

---

## 技术参考

所有技术参数（关节定义、坐标系、re-parenting 参数、硬件配置、场景布局常量）详见 `TECHNICAL_REFERENCE.md`。
