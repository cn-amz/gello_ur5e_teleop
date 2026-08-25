# 真机录制与 SmolVLA 执行回放

本工具将已保存的机器人关节状态、夹爪命令和双相机图像，在 MuJoCo 桌面场景中按原始时间轴播放。它是**只读的离线分析工具**：不会导入 RTDE、打开串口或相机设备，也不会向真机发送命令。

回放入口：

```bash
cd /home/kaly-guo/CodeSpcae/gello_teleop
conda run -n smolvla_ur5e python -m data_collection.replay_session <录制目录>
```

若已激活同一环境，也可以直接执行 `python -m ...`。该环境需要可显示 MuJoCo 和 OpenCV GUI；若窗口无法出现，见下文“常见问题”。

## 能回放什么

| 输入 | 目录示例 | 机器人状态与夹爪 | 录制画面 |
|---|---|---|---|
| 原始遥操作 session | `/media/kaly-guo/gello_data/pick_banana/session_*` | `events.jsonl` 中每个已接入的 `control_tick`；默认使用 `robot.q_rad`，不存在时回退到 `requested_q_rad` | NPY RGB 双相机帧；腕部为 `wrist_d435i`，外置为 `external` |
| SmolVLA 诊断包 | `/media/kaly-guo/gello_data/smolvla_diagnostics/run_*` | `control.npz` 中 `dispatch` 事件的 `measured_q`；也保存对应夹爪命令 | `inference.npz` 引用的 JPEG；`cam1` 是腕部 D435i，`cam2` 是固定外置相机 |

回放会同步显示：

- MuJoCo 中按记录关节角摆放的 UR5e + AG95；
- 两个独立 OpenCV 窗口中的已录制腕部、外置 RGB 图像。

SmolVLA 的控制频率通常高于图像推理频率。因此每个控制时刻会显示“不晚于当前控制时刻、最近一次用于推理”的双相机 JPEG；这是预期行为，并非丢帧。原始 session 则按每个控制 tick 记录的相机 frame id 查找图像。

回放不包含未被记录的物体位姿、物体接触过程或真实动力学。因此它可以核对“机器人、夹爪和相机当时看到了什么”，但不能单凭回放断言真实抓取接触是否成功。

## 最短操作流程

### 回放一段原始真机采集

```bash
cd /home/kaly-guo/CodeSpcae/gello_teleop
conda run -n smolvla_ur5e python -m data_collection.replay_session \
  /media/kaly-guo/gello_data/pick_banana/session_YYYYmmdd_HHMMSS
```

原始 session 若保存了 `camera_calibration.json`，回放会从其中读取腕部 D435i 彩色相机内参并设置 MuJoCo 视场角。

### 回放一次 SmolVLA 执行

```bash
cd /home/kaly-guo/CodeSpcae/gello_teleop
conda run -n smolvla_ur5e python -m data_collection.replay_session \
  /media/kaly-guo/gello_data/smolvla_diagnostics/run_1786015155025505084
```

诊断包不保存 D435i 内参，所以腕部仿真相机保留场景默认的 `42°` FOV；录制 JPEG 本身仍按原始画面显示。`run_1786015135141502242` 没有有效的 control records，不能用于运动回放。

## 启动参数

```bash
python -m data_collection.replay_session <录制目录> \
  [--speed 1.0] \
  [--sim-camera external|wrist|overview|free] \
  [--state-source measured|requested] \
  [--external-calibration <calibration_result.json>]
```

| 参数 | 默认值 | 用途 |
|---|---:|---|
| `--speed` | `1.0` | 播放速度倍率；必须大于 0，例如 `0.5` 慢放、`2.0` 加速。 |
| `--sim-camera` | `external` | MuJoCo 窗口初始视角。`external` 为标定外置相机，`wrist` 为腕部 D435i，`overview` 为辅助总览，`free` 为自由视角。 |
| `--state-source` | `measured` | `measured` 优先用实测关节角；`requested` 始终显示控制请求目标，用于比较跟踪误差。 |
| `--external-calibration` | 已验收外参文件 | 替换外置相机的 eye-to-hand 标定结果；仅应传入同一真机、同一安装关系下已验收的文件。 |

例如，慢放并从自由视角开始：

```bash
conda run -n smolvla_ur5e python -m data_collection.replay_session \
  /media/kaly-guo/gello_data/smolvla_diagnostics/run_1786015155025505084 \
  --speed 0.5 --sim-camera free
```

## 运行时操作

MuJoCo 窗口获得焦点后使用下列按键切换仿真视角：

| 按键 | 操作 |
|---|---|
| `1` | 标定外置相机视角（默认）。 |
| `2` | 腕部 D435i 视角。 |
| `3` | 桌面总览，仅用于辅助观察，不代表真实相机。 |
| `4` | 自由视角。用鼠标旋转/平移，用滚轮缩放。 |
| `C` | 在外置、腕部、总览、自由视角之间循环切换。 |

录像 RGB 窗口获得焦点后：

| 按键 | 操作 |
|---|---|
| `Space` | 暂停或继续。 |
| `Esc` / `q` | 退出回放。 |

`Space` 和退出键由 OpenCV 录像窗口处理；若无响应，请先点击任意一个 `Recorded ... RGB` 窗口。相机切换键由 MuJoCo 窗口处理；请先点击 MuJoCo 窗口。

## 相机标定与坐标关系

固定外置相机默认读取：

```text
calibration/external_20260729/calibration_result.json
```

使用该文件的 `recommended_extrinsics`：

- 方法：`park`
- 变换：`base_T_external_camera`
- 相对 RTDE `base_link` 的相机位置：`[0.547045, -0.292883, 0.651876] m`
- 重投影 RMS：`0.1046515873 px`
- 外置相机垂直 FOV：`44.247791°`

MuJoCo menagerie 的 UR5e 基座与 RTDE `base_link` 坐标系相差 `Rz(180°)`。回放已在应用外参时处理这一关系，并使用 OpenCV→MuJoCo 轴转换 `diag(1, -1, -1)`；该修正解决了此前外置画面旋转 `180°` 的问题。默认 `external` 视角应与真实外置视频的空间关系相符；`overview` 不用于标定对照。

## 回放场景、桌面和碰撞

回放与规划抓取使用不同场景，避免无关物体干扰检查：

| 用途 | 场景 |
|---|---|
| 回放 | `scenes/scene_desktop_replay.xml` |
| 规划 / 抓取 | `scenes/scene_desktop_pick_place.xml` |

回放场景只包含 UR5e、AG95、腕部 D435i、桌面、地面、相机和照明；箱子、瓶子、杯子、标记物等仅保留在规划场景中。

桌面顶面是 `z = 0.615 m`（桌面 box 中心 `z = 0.600 m`，半厚 `0.015 m`）。回放启动时机械臂基座会放到 `[0, 0, 0.615]`，使它位于桌面顶面，而不是先前错误地埋入桌面 `15 mm`。桌面碰撞仍然开启：在有效 SmolVLA 包 `run_1786015155025505084` 的 2876 帧检查中，桌面接触数为 0，TCP 最小间隙约为 `29.9 mm`。

## AG95 夹爪在仿真中的含义

AG95 已建模为平行双指，而不是旋转收拢式夹爪：两片夹爪保持平行并沿横向对称平移。

- 控制接口保持 `0–255`：`0` 为全开，`255` 为全闭。
- 单侧行程为 `55.4969463769 mm`，总开口约 `111 mm`；物理步进下满闭合开口约 `0.19 mm`。
- 碰撞模型采用简化 box/capsule，与桌面和普通物体碰撞，但不发生夹爪自碰撞；同时排除了与固定腕部安装位置的假碰撞。
- `gripper_pinch` 位于两指中点，是平行夹爪的 TCP。

因此，回放中若夹爪没有完全闭合，先检查记录的 `gripper_ctrl`。在上述有效 VLA 包中，最小平行 jaw gap 约 `6.01 mm`，原因是录制命令没有达到 `255`，而不是桌面阻挡夹爪。

## 回放前后的检查清单

1. 确认目录是完整的 `session_*` 或含 `control.npz` 的 `run_*`，并且没有正在写入。
2. 先以默认 `external` 视角播放，核对外置 MuJoCo 画面与录制外置 RGB 的桌面、基座相对位置。
3. 在有误差时，切到 `wrist` 与 `free` 视角区分相机外参问题、机器人状态问题和桌面碰撞问题。
4. 需要分析跟踪而非真实执行姿态时，用 `--state-source requested` 重播，并与默认 `measured` 对照。
5. 若需验证接触或抓取成功，请回到原始视频、控制记录和相应规划场景；回放场景中没有被录制物体。

## 常见问题

| 现象 | 排查方式 |
|---|---|
| 提示缺少 `events.jsonl` | 传入的是原始 session 时必须选择 session 根目录，而非其子目录。 |
| VLA 包提示没有有效 control ticks | 检查 `control.npz` 是否存在 `dispatch` 事件；仅有推理图像的诊断包不能回放机器人。 |
| MuJoCo / RGB 窗口不出现 | 确认本机图形显示可用，并使用带 GUI 的 `opencv-contrib-python`，而非仅 `opencv-python-headless`。可执行 `python -c "import cv2; print(cv2.__version__, cv2.currentUIFramework())"` 检查 GUI 后端。 |
| `Space`、`q` 无效 | 点击任意录像 RGB 窗口后重试。 |
| `1`–`4`、`C` 无效 | 点击 MuJoCo 窗口后重试。 |
| 外置视角位置正确但画面上下颠倒 | 先确认使用默认已验收标定文件；当前实现已处理 OpenCV→MuJoCo 的 180° 翻转，勿在场景 XML 中再次手动翻转。 |
| 仿真夹爪看似未闭合 | 对照该帧的 `gripper_ctrl`；它可能是记录命令未达到全闭合，而非碰撞问题。 |

实现入口为 [`data_collection/replay_session.py`](../data_collection/replay_session.py)，回放场景为 [`scenes/scene_desktop_replay.xml`](../scenes/scene_desktop_replay.xml)。
