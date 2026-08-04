# 真机遥操数据采集（第一阶段：全链路原始数据）

本目录的目标是先把腕部 D435i、固定外置 RGB 相机、DH AG-100、UR5e 和 GELLO 的数据在同一主机时钟下完整连通。最终训练数据格式已确定为 **LeRobot v3.0**；本目录保留的是可审计、无损的 staging 格式，随后转换为 LeRobot，避免采集时因视频编码或重采样策略丢失信息。采集只读传感器状态；不会新增任何 UR5e 或夹爪运动命令。

每条抓取放置轨迹都从同一初始状态开始。完成 L0/L1 检查后，先预览复位计划，再显式执行 HOME 复位；机械臂到达 HOME 后，夹爪会自动张开：

```bash
python -m teleop.real.reset_robot
python -m teleop.real.reset_robot --execute
```

然后启动真机遥操并录制：

```bash
conda activate smolvla_ur5e
cd ~/CodeSpcae/gello_teleop
python teleop/gello_teleop.py --target mirror \
  --record-dir /media/kaly-guo/gello_data \
  --task pick_banana
```

复位目标是与 GELLO 映射配对的六轴位置 `[-90°, -90°, -90°, -90°, +90°, 0°]`。复位脚本只使用受控 `moveJ`；若回 HOME 失败，夹爪不会张开。`--task` 是必填任务标签，只允许小写英文、数字和下划线，且必须以英文开头，例如 `pick_banana`。程序启动后会先打开相机，但只有 GELLO 与 UR5e 对齐并按下接入键（`mirror` 为 MuJoCo 窗口的 `Space`，`real` 为控制终端的 `Enter`）后才创建 `/media/kaly-guo/gello_data/pick_banana/session_*/` 并开始保存。未接入、对齐被拒绝或初始化失败不会创建空目录；一次成功接入到 `Ctrl+C` 为一条完整示范。完成后 `Ctrl+C` 写入该条轨迹的 `summary.json`，复位并开始下一条。

`--record-dir` 必须搭配 `--target real` 或 `--target mirror`，并且必须给出 `--task`。若 D435i/`pyrealsense2` 未就绪，程序会明确失败；这避免产生“看似完整、实际缺相机”的示教。

每次**成功接入**创建 `/media/kaly-guo/gello_data/<task>/session_YYYYmmdd_HHMMSS/`：

```text
session.json             # 采集元数据、格式版本、相机内参与深度尺度
events.jsonl             # 一行一个有 host_timestamp_ns 的控制 tick / 相机帧
rgb/00000000.npy         # RGB uint8，H×W×3，RGB 顺序，完全无损
depth/00000000.npy       # 深度 uint16，H×W；米值 = raw × depth_scale_m
summary.json             # 实际保存数与因背压丢弃数
```

控制 tick 包含：GELLO 7 轴原始角度、映射后的请求关节角、夹爪 `ctrl`、实时 UR5e 实测关节位置/速度/TCP 位姿、DH 夹爪位置和夹持状态、遥操阶段和最近的相机帧 ID。相机帧含设备时间、主机时间、RGB/深度以及当前可用的 D435i 加速度计/陀螺仪数据。外置相机默认使用已实测的稳定别名 `usb-LRCP_P1080P_LRCP_P1080P_200901010001-video-index0`，其 RGB 帧在 `external_rgb/`。

相机与写盘均在后台线程中运行，队列满时只丢弃相机帧或记录计数，绝不阻塞 50 Hz 控制环。收尾时请检查 `summary.json` 的 dropped 计数。

LeRobot v3.0 转换将以控制 tick 为动作主时钟，并按最近邻/最大允许时间差绑定两路相机帧；该容差会在真实双相机流跑通后依据丢帧统计确定。实时双相机预览可加 `--camera-preview`；显示线程与采集、控制线程隔离。

完成一段无丢失的会话后，转换命令为：

```bash
python data_collection/convert_to_lerobot.py /media/kaly-guo/gello_data/pick_banana/session_YYYYmmdd_HHMMSS \
  --repo-id local/gello_ur5e --root datasets/gello_ur5e --task pick_banana
```

输出特征固定为 `observation.state`（实测 UR5e 6 轴 + 夹爪）、`action`（6 轴目标 + 夹爪命令）、`observation.images.wrist_rgb`、`observation.images.wrist_depth` 与 `observation.images.external_rgb`。深度以毫米 `uint16` 写入 LeRobot depth video。

依赖清单见 `requirements-hardware.txt`。当前 `lerobot==0.6.0` 原生写出 v3.0 数据，正是本项目采用的版本。仍需安装 PyAV（`av`，提供视频编解码链路）和 `imageio-ffmpeg`；D435i 还需要 `pyrealsense2`。

注意：LeRobot 会依赖无 GUI 的 `opencv-python-headless`，它适合训练服务器、但**不能打开预览或标定窗口**。在本机安装 LeRobot 后，务必执行下面这条命令，让带 Qt GUI 和 ArUco 模块的 OpenCV 最后覆盖 `cv2`：

```bash
python -m pip install --force-reinstall --no-deps opencv-contrib-python==4.13.0.92
```

可用以下命令确认结果中包含 `QT`、`GTK` 等 GUI 后端，而不是空字符串：

```bash
python -c "import cv2; print(cv2.__version__, cv2.currentUIFramework())"
```

完成安装后，先执行 `python -m teleop.real.check_hardware`，再按 `calibration/README.md` 的两阶段 hand-eye 流程生成腕部与外置相机的标定结果。
