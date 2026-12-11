# SmolVLA → MuJoCo 仿真接入操作指南

本页是 [`SMOLVLA_AUTONOMY_RUNBOOK.md`](SMOLVLA_AUTONOMY_RUNBOOK.md) 的**离线前置阶段**：它复用
同一 ONNX worker、双 RGB 相机顺序、7D state/action、50 Hz scheduler 和 JSONL 审计，但把 RTDE、
真实 D435i 和外置 UVC 相机替换为 `PickPlaceEnv` 的 MuJoCo 场景与渲染器。

它从不连接 UR5e、夹爪、D435i 或 `/dev/video*`，也不接受 `--execute`。通过本页不等于可以跳过
真机 Runbook 的 GPU 自检、60 秒 hardware dry-run 或人工安全检查。

> **ROS 2 隔离式仿真（当前推荐）**：若需要独立 MuJoCo viewer、ROS 2 action/observation topic，或要避免
> 旧进程内 simulation backend 与 RTDE 适配层耦合，请使用相邻工作空间的
> [`smolvla_ros2_ws/README.md`](../../smolvla_ros2_ws/README.md)。该路径由 bridge 独占 MuJoCo，C++ relay
> 独占 ROS 图像解码/配对并写 latest-only shared memory，policy client 仍复用本仓库的既有 ONNX worker、RTC、
> scheduler 与 controller；默认 JPEG 双相机 transport，原始 raw transport 可显式回退。按新 README 的
> `simulation_policy.launch.py` 启动 relay + policy，不要改用旧的直接 `policy_client.launch.py`。本页第 3 节的
> 命令仅保留为旧进程内接入的历史/离线前置流程，不与 ROS 2 bridge 同时启动。

> ROS 2 bridge 的 `external_rgb_camera` 默认读取
> `calibration/external_20260729/calibration_result.json` 并配置 MuJoCo 位姿/FOV；香蕉的三个可视 capsule
> 也都是碰撞面。相机安装或标定文件改变时，应在 bridge launch 覆盖 `external_camera_calibration:=...`，并重新
> 做固定 seed 的抓取基线，详见相邻工作空间 README。

## 1. 当前接入状态与边界

| 层 | 当前实现 | 状态 |
|---|---|---|
| 策略 | 本地 ONNX / CUDA worker，RTC 自动识别 | 已复用 |
| 观测 | MuJoCo `d435i_rgb_camera` → cam1；`external_rgb_camera` → cam2，均为 RGB 640×480 | 已接入 |
| 状态 | 六个 UR5e 关节 + AG95 闭合度 `[0, 1]` | 已复用 7D 契约 |
| 动作 | 6 个绝对关节目标 + 夹爪闭合度，送入 `PickPlaceEnv` 的 position actuator | 已接入 |
| 调度/审计 | 原有 `AutonomyController`、action chunk scheduler、`autonomy_runs/run_*` | 已复用 |
| 真机安全 | RTDE health、速度/加速度、真实 TCP floor veto、DH Modbus 反馈 | **不在仿真路径** |

仿真使用场景 `scenes/scene_desktop_fruit_pick_place.xml`：UR5e、AG95、腕部 D435i、标定外置相机、
右侧香蕉与左侧白盒。场景/AG95 的现状和已知物理辅助约束见
[`planning/HANDOVER_FRUIT_PLANNING.md`](../planning/HANDOVER_FRUIT_PLANNING.md)。特别注意，当前稳定搬运使用
`CONTACT_VALIDATED_CONSTRAINT`，因此成功 rollout 不是纯接触动力学或 sim-to-real 成功率。

## 2. 一次性环境确认

使用同一个 `smolvla_ur5e` 环境；已核验它包含 MuJoCo、Gymnasium、ONNX Runtime、PyYAML。无显示器或远程
终端请使用 EGL：`MUJOCO_GL=egl` 必须在 Python 导入 MuJoCo 前设置。

```bash
conda activate smolvla_ur5e
cd /home/kaly-guo/CodeSpcae/gello_teleop
export MUJOCO_GL=egl
export SMOLVLA_GPU_LIBS="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$SMOLVLA_GPU_LIBS/cu13/lib:$SMOLVLA_GPU_LIBS/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python - <<'PY'
import mujoco, gymnasium, onnxruntime, yaml
print('MuJoCo:', mujoco.__version__)
print('ONNX Runtime:', onnxruntime.__version__)
PY
nvidia-smi
```

`nvidia-smi` 必须能列出目标 GPU；CUDA 动态库存在但没有可见的 GPU 时，runtime 会 fail-closed，拒绝以 CPU
fallback 继续本接入流程。

先确认模型路径。仿真配置独立保存，避免为试验改动真机启动 YAML：

```bash
grep '^models:' smolvla_edge_deploy/configs/smolvla_simulation_2hz.yaml
```

如需切换 checkpoint，按原 Runbook 的模型目录规则，只修改这个 YAML 的 `models:` 到包含
`deploy_config.json`、`norm.npz`、`g1_prefix.onnx`、`g2_denoise.onnx` 的 `onnx/` 目录。

## 3. 分层启动与验收

### A. 只验证仿真输入契约（不加载 ONNX）

```bash
MUJOCO_GL=egl PYTHONPATH=. python -m smolvla_edge_deploy.edge.test_simulation
MUJOCO_GL=egl PYTHONPATH=. python -m planning.test_smolvla_contract
```

这两项只验证 7D 约定、两张 RGB 帧和模拟后端；不会加载模型或访问硬件。上面的 CUDA export 不只给
子进程使用：`edge.runtime` 在本 Python 进程加载 provider，必须在启动前获得该动态库路径。

### B. 先沿用原有 ONNX 自检

该步仍与真机 Runbook 第 1 节完全相同，只读取本地模型：

```bash
python -m smolvla_edge_deploy.edge.runtime \
  --config smolvla_edge_deploy/configs/smolvla_simulation_2hz.yaml
```

必须看到 `[runtime] warmup done` 与 `[runtime] self_test PASS` 后再进入下一步。

### C. 启动 60 秒仿真闭环

```bash
MUJOCO_GL=egl python -m smolvla_edge_deploy.edge.autonomy \
  --backend sim \
  --config smolvla_edge_deploy/configs/smolvla_simulation_2hz.yaml \
  --sim-seed 0 \
  --log-dir autonomy_runs/simulation
```

默认固定 seed `0`、关闭 domain randomization，便于与同一模型版本重复比较。正常结束显示
`[Autonomy] stopped: runtime_timeout`；`Ctrl+C` 显示 `operator_stop`。它会创建
`autonomy_runs/simulation/run_*/events.jsonl`，但不会出现 RTDE、UVC 或夹爪串口连接日志。

要测现有随机化场景，显式增加 `--sim-domain-randomization` 并更换 `--sim-seed`；每次结果必须连同 YAML
模型路径、git revision、seed 和该目录中的 `summary.json` 一起记录。不要把随机化结果与固定 seed 基线混合。

## 4. 审计检查与进入真机的门槛

```bash
latest=$(ls -dt autonomy_runs/simulation/run_* | head -1)
rg -n '"event": "(state|stop|inference_result|dispatch)"|inference_timeout|controller_error' \
  "$latest/events.jsonl"
cat "$latest/summary.json"
```

本阶段的最低通过条件：

- `mode` 为 `simulation`，且不出现 `sensor_not_ready`、`inference_timeout` 或 `controller_error`；
- `inference_result` 的 `input_state` 是 7D 有限数，`dispatch.raw_action` 为 7D；
- `cam1` 始终是腕部 RGB、`cam2` 始终是固定外置 RGB，尺寸均为 640×480；
- 记录模型目录、seed、是否随机化和任务终止/失败现象，而不仅记录“看起来动了”。

这个阶段只证明软件集成。要进入真机，回到
[`SMOLVLA_AUTONOMY_RUNBOOK.md`](SMOLVLA_AUTONOMY_RUNBOOK.md) 从第 1 节开始，使用**真机 YAML**和默认
`--backend real`；不要在真机命令中添加 `--backend sim`，也不要把 `--execute` 添加到本页命令。

## 5. 当前已知差异与下一步

1. ONNX checkpoint 来自真实双相机数据；MuJoCo 的光照、材质、香蕉外观和相机噪声仍有 domain gap。
2. 仿真 AG95 与真机 DH AG-100/已设置的示教器 TCP 不完全同构；仿真不验证真实 TCP floor 或夹爪力。
3. 当前模拟执行直接使用环境关节 position actuator，未复用真机 `SafetyFilter`。因此仿真失败/成功都不能
   用来调低真机保护阈值或修改 servoJ 参数。
4. 下一阶段应增加每轮的成功/失败标签、关节/末端轨迹和双 RGB runtime package，再在固定 seed、随机域、
   感知噪声域分组比较 checkpoint；完成后才讨论用成功仿真轨迹做保守微调。
