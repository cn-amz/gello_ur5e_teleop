# GELLO → UR5e MuJoCo Teleoperation

使用 GELLO 物理臂遥操 MuJoCo 仿真中的 UR5e 机械臂。

## 文件说明

```
gello_teleop/
├── gello_driver.py          # GELLO Dynamixel 电机驱动
├── gello_teleop.py          # 主遥操程序（运行这个）
├── scene_ur5e_gripper.xml   # MuJoCo 场景（UR5e）
├── assets -> ...            # 模型 mesh 文件（软链接）
└── README.md
```

## 快速开始

### 1. 激活环境

```bash
conda activate smolvla_ur5e
```

### 2. 连接 GELLO 硬件

- 给 GELLO 电机接上外部电源（12V）
- 用 U2D2/USB 线连接电脑
- 在 Dynamixel Wizard 确认波特率是 **57600 bps**，Protocol **2.0**

### 3. 确认电机 ID

运行：
```bash
python gello_driver.py
```
会扫描总线上所有电机的 ID，应看到 `[1, 2, 3, 4, 5, 6]`。

### 4. 校准（重要！）

首次使用需要校准零位。编辑 `gello_driver.py` 中的：
```python
JOINT_DIRECTIONS = [1, 1, 1, 1, 1, 1]   # 方向反转修改为 -1
JOINT_OFFSETS = [0.0, ...]               # 零位偏移（弧度）
```

### 5. 启动遥操

```bash
python gello_teleop.py
```

应该弹出 MuJoCo 窗口，UR5e 会跟随 GELLO 运动。

## 配置说明

### 电机参数 (`gello_driver.py`)

| 参数 | 说明 |
|------|------|
| `DEVICE_PORT` | 串口设备，默认 `/dev/ttyUSB0` |
| `BAUDRATE` | 波特率，Dynamixel Wizard 显示的值 |
| `MOTOR_IDS` | 电机 ID 列表，从底座到末端 |
| `DXL_RESOLUTION` | 编码器分辨率（通常 4096） |

### 关节映射 (`gello_teleop.py`)

| 参数 | 说明 |
|------|------|
| `GELLO_TO_UR5E_MAP` | GELLO 关节号→UR5e 关节号的映射 |
| `JOINT_SCALES` | 缩放系数 |
| `JOINT_OFFSETS` | 零位偏移（弧度） |
| `SMOOTH_ALPHA` | 平滑因子，越大越平滑但延迟更高 |

### UR5e 关节顺序

| 序号 | 关节名 | 说明 |
|------|--------|------|
| 0 | shoulder_pan | 底座旋转 |
| 1 | shoulder_lift | 大臂俯仰 |
| 2 | elbow | 肘关节 |
| 3 | wrist_1 | 小臂旋转 |
| 4 | wrist_2 | 手腕俯仰 |
| 5 | wrist_3 | 末端旋转 |

## 故障排查

| 问题 | 解决 |
|------|------|
| `Failed to open port` | `sudo usermod -aG dialout $USER && newgrp dialout` |
| 电机不响应 | 检查外部电源、波特率、电机 ID |
| 关节方向反了 | 在 `JOINT_DIRECTIONS` 中把对应关节改为 `-1` |
| 延迟太大 | 降低 `SMOOTH_ALPHA`（如 0.05） |
| MuJoCo 窗口不显示 | 确认 `DISPLAY` 变量已设置 |

## 下一步

- [ ] 添加 Robotiq 2F-85 夹爪模型
- [ ] 添加逆运动学模式（EFF 遥操）
- [ ] 集成 LeRobot 数据录制管线
