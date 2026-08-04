# 真机双相机采集：快速启动

适用范围：GELLO → UR5e 遥操作，采集腕部 D435i RGB-D、外置 RGB、UR5e / GELLO / DH AG-100 状态；最终可转换为 LeRobot v3.0。

## 1. 每次开机前

1. 示教器处于 **Normal**，机器人松刹车，并切换到 **Remote Control**。
2. 确认急停可随手触及，UR5e、GELLO、夹爪和两台相机均已接通。
3. 在终端执行：

```bash
conda activate smolvla_ur5e
cd ~/CodeSpcae/gello_teleop
python -m teleop.real.check_hardware
```

该检查是只读的；任何关键项失败都不要启动真机遥操。

首次安装或重新安装 `lerobot` 后，先恢复带窗口的 OpenCV（否则 `--camera-preview` 无法显示）：

```bash
python -m pip install --force-reinstall --no-deps opencv-contrib-python==4.13.0.92
python -c "import cv2; print(cv2.__version__, cv2.currentUIFramework())"
```

第二条命令应显示 `QT`、`GTK` 等 GUI 后端，而不是空字符串。

## 2. 推荐启动顺序

```bash
# L0：软件测试，无硬件运动
python teleop/real/run_tests.py

# L1：真实硬件只读检查
python -m teleop.real.check_hardware

# 每条轨迹先回到配对 HOME。第一条命令只预览，第二条才实际运动：
# 机械臂到达 HOME 后，夹爪会自动张开。
python -m teleop.real.reset_robot
python -m teleop.real.reset_robot --execute

# L2：完整连接和滤波，但绝不向机械臂发运动指令
python teleop/gello_teleop.py --target mirror --dry-run --no-gripper --camera-preview

# L3：真机遥操、双相机预览并录制
python teleop/gello_teleop.py --target mirror \
  --record-dir /media/kaly-guo/gello_data \
  --camera-preview \
  --task pick_banana
```

双相机预览在独立 OpenCV 窗口运行，不会阻塞 50 Hz 控制环。腕部 D435i 在左，外置相机在右；若外置相机路径发生变化，用 `--external-camera /dev/v4l/by-id/...` 显式指定。

复位脚本的 HOME 是与 GELLO 映射配对的六轴位置 `[-90°, -90°, -90°, -90°, +90°, 0°]`。它只用受控 `moveJ`，不会使用流式 `servoJ`；若回 HOME 失败，夹爪不会张开。若夹爪内仍夹有物体，执行 `--execute` 前应确认该物体可在 HOME 位安全释放。

## 3. 接入、操作与退出

程序启动后处于 `WAITING`，此时机械臂不会跟随 GELLO：先把 GELLO 六轴摆到与 UR5e 当前关节角相差 **10°以内**，点击 MuJoCo 窗口，然后按 **Space** 接入。`--target real` 无 MuJoCo 窗口时，在控制终端按 **Enter** 接入。接入后约 2 秒平滑过渡到跟随。

`--record-dir` 必须同时给出 `--task`。任务名只允许小写英文、数字和下划线，且必须以英文开头，例如 `pick_banana`。带录制参数启动时，程序只会打开两路相机和可选预览，**不会**创建 `/media/kaly-guo/gello_data/pick_banana/session_*`，也不会写入图片或机器人状态。仅当 Space/Enter 接入请求通过对齐检查后，才会创建 session 并开始保存；若未接入、对齐被拒绝或录制初始化失败，不会留下空会话目录。任务名会写入 `session.json`，终端会打印实际创建的 session 路径。

- `G`：切换夹爪开/关。
- `Esc`：立即脱离遥操；`Q` / `Esc` 可关闭相机预览。
- `Ctrl+C`：结束本条示范并正常退出；程序会停止 servo、相机与控制脚本，并写入 `summary.json`。

第一次使用或现场异常时，立即使用急停；不要为了“测试”绕过软件安全限幅。

## 4. 录制后检查与转换

成功接入并退出后，最新会话位于 `/media/kaly-guo/gello_data/pick_banana/session_*/`。先检查 `summary.json` 内的 dropped 计数；确认可接受后转换：

```bash
python data_collection/convert_to_lerobot.py /media/kaly-guo/gello_data/pick_banana/session_YYYYmmdd_HHMMSS \
  --repo-id local/gello_ur5e --root datasets/gello_ur5e --task pick_banana
```

相机和机器人空间关系的标定不在每次采集前执行；相机、夹具或安装位置变化后，按 [双相机标定命令和结果说明](../calibration/README.md) 重新完成即可。更完整的安全规则与故障诊断见 [操作指南](OPERATION.md) 和 [真机交接](HANDOVER_REAL_HARDWARE.md)。
