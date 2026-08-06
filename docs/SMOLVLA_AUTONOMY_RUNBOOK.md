# SmolVLA 自主执行操作指南

适用任务：固定场景中的“香蕉 → 白纸”。`cam1` 固定为腕部 D435i RGB，`cam2` 固定为
外置 RGB；模型输出为 50×7 的关节目标，不能交换相机、改变物体布局或把输出改为末端位姿。

本指南的顺序是：**先验证推理，再启动下发**。前一阶段通过后才进入后一阶段。
两个命令不是两个常驻服务：推理自检结束后退出；下发命令会为本次会话自行创建隔离的 CUDA
推理子进程。

## 0. 一次性准备

```bash
conda activate smolvla_ur5e
cd /home/kaly-guo/CodeSpcae/gello_teleop

export SMOLVLA_MODELS=/home/kaly-guo/CodeSpcae/gello_teleop/smolvla_edge_deploy/onnx
# CUDA 13 / cuDNN 9 are installed by pip inside this Conda environment.
# The standalone runtime self-test needs them in the dynamic-linker path.
export SMOLVLA_GPU_LIBS="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$SMOLVLA_GPU_LIBS/cu13/lib:$SMOLVLA_GPU_LIBS/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
test -f "$SMOLVLA_MODELS/deploy_config.json"
```

执行前确认：香蕉、白纸和两台相机保持训练时的固定布局；UR5e 已上电、`RUNNING`、
`NORMAL`、`Remote Control`；急停可立即触及；工作空间内没有人或障碍物。

## 1. 先开推理：GPU/ONNX 自检

此命令只加载本地 ONNX 权重并在 RTX 4060 上运行 warmup 与参考输出对比；**不打开相机，
不连接 RTDE，也不发送任何机械臂或夹爪指令**。

```bash
python -m smolvla_edge_deploy.edge.runtime --models "$SMOLVLA_MODELS"
```

仅当命令以 0 退出，且出现以下两行后，才进入下一步：

```text
[runtime] warmup done
[runtime] self_test PASS
```

出现 CPU fallback、`self_test` 失败或 CUDA provider 缺失时，停止操作并排查环境；不要启动
下发程序。

## 2. 再开下发：60 秒 dry-run

dry-run 会启动它自己的推理子进程，打开 D435i 与外置相机，连接 UR5e dashboard/RTDE receive，
并在内存中完成 50 Hz 的动作调度与安全过滤。它**不会创建 RTDE control interface，也不会写入
机械臂或夹爪**。

```bash
python -m smolvla_edge_deploy.edge.autonomy --models "$SMOLVLA_MODELS"
```

不要用 `timeout` 包裹此命令，也不要在模型加载阶段提前按 `Ctrl+C`。等待它自然在 60 秒后以
`runtime_timeout` 结束。`Ctrl+C` 是人工安全退出，会记为 `operator_stop`。

启动门控顺序如下：

1. CUDA 子进程最多有 10 秒完成模型加载和 ONNX 自检；未 ready 前不连接 RTDE。
2. RTDE receive 建连后，最多等待 2 秒取得一对新鲜双相机帧；期间不 arm、不启动 watchdog、
   不下发动作。
3. 只有两相机帧龄 ≤100 ms、两相机时间差 ≤50 ms 后，才进入 `armed`。

检查最近一次审计记录：

```bash
latest=$(ls -dt autonomy_runs/run_* | head -1)
rg -n '"event": "(state|stop|inference_result)"|sensor_not_ready|inference_timeout|backend_rejected' \
  "$latest/events.jsonl"
```

同时检查 `dispatch` 审计和异步审计队列的丢弃计数。以下分析只使用 Python 标准库；它读取日志，
不会连接硬件或改变运行结果：

```bash
rg -n '"event": "(state|stop|inference_result|dispatch)"|sensor_not_ready|inference_timeout|backend_rejected|controller_error' \
  "$latest/events.jsonl"
python - "$latest/events.jsonl" "$latest/summary.json" <<'PY'
import json
import math
import sys

events_path, summary_path = sys.argv[1:]
with open(events_path, encoding="utf-8") as stream:
    events = [json.loads(line) for line in stream if line.strip()]
dispatches = [event for event in events if event.get("event") == "dispatch"]
with open(summary_path, encoding="utf-8") as stream:
    dropped_events = json.load(stream).get("dropped_events")

print(f"dispatches={len(dispatches)} dropped_events={dropped_events}")
times = [event["monotonic_ns"] for event in dispatches]
intervals_ms = [(later - earlier) / 1_000_000 for earlier, later in zip(times, times[1:])]
if intervals_ms:
    print(
        "cadence_ms "
        f"count={len(intervals_ms)} min={min(intervals_ms):.3f} "
        f"median={sorted(intervals_ms)[len(intervals_ms) // 2]:.3f} "
        f"max={max(intervals_ms):.3f}"
    )

transitions = []
previous_block = None
previous_target = None
target_deltas = []
boundary_deltas = []
previous_weight = {}
weight_regressions = []
for event in dispatches:
    block = event.get("block_id")
    if previous_block is not None and block != previous_block:
        transitions.append((event.get("monotonic_ns"), previous_block, block))
    outgoing = event.get("outgoing_block_id")
    weight = event.get("blend_weight")
    if outgoing is not None and isinstance(weight, (int, float)):
        key = (outgoing, block)
        if key in previous_weight and weight < previous_weight[key]:
            weight_regressions.append((event.get("monotonic_ns"), key, previous_weight[key], weight))
        previous_weight[key] = weight
    target = event.get("blended_joint_target")
    if isinstance(target, list) and len(target) == 6 and all(
        isinstance(value, (int, float)) and math.isfinite(value) for value in target
    ):
        if previous_target is not None:
            delta = [abs(current - prior) for current, prior in zip(target, previous_target)]
            target_deltas.append(max(delta))
            if previous_block is not None and block != previous_block:
                boundary_deltas.append(max(delta))
        previous_target = target
    else:
        previous_target = None
    previous_block = block

print(f"block_transitions={len(transitions)} sample={transitions[:10]}")
print(f"blend_weight_regressions={weight_regressions[:10]}")
print(
    "adjacent_blended_target_max_abs_rad "
    f"all={max(target_deltas, default=None)} "
    f"at_block_transition={max(boundary_deltas, default=None)}"
)
PY
```

审计验收清单：

1. 每个 `dispatch` 都必须包含 `action_time_ns`、`block_id`、`blend_weight`、
   `outgoing_joint_target`、`incoming_joint_target`、`blended_joint_target`、
   `filtered_joint_target` 和 `measured_q`。
2. 在每个动作块过渡中，`blend_weight` 必须从 0 开始、单调上升，并在 200 ms 内达到 1；除非有
   更新的动作块抢占该过渡。
3. 比较每次 `block_id` 变化前后的相邻 `blended_joint_target`；不得出现直接替换造成的 2–11°
   跳变。
4. 确认没有 `sensor_not_ready`、`inference_timeout`、`backend_rejected` 或
   `controller_error` 事件结束本次运行，且 `dispatch` 节奏保持在约 20 ms。
5. 将任何 floor-veto/hold 区间视为独立的安全事件；不能把它当作正常动作块混合正确的证据。

通过条件：最终原因为 `runtime_timeout`，且日志中没有 `sensor_not_ready`、
`inference_timeout`、`backend_rejected` 或 `controller_error`。dry-run 的 dispatch 事件必须带有
`"would_send": true`。

## 3. 真机下发（仅在 dry-run 通过后）

再次确认场景、急停和示教器状态后，显式给出两个开关：

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --models "$SMOLVLA_MODELS" \
  --execute --confirm-fixed-task
```

该命令会在通过与 dry-run 相同的启动门控后创建 RTDE control interface，并以 50 Hz 执行。模型
每次输出 50 个未来关节目标（1 秒视界）；当前 4060 的单块推理约 220–240 ms，调度器会跳过已
过期的前 11–12 点。调度器按观测时刻的全局时间轴在动作点间插值，并在每次有效块切换时仅对六个
关节目标进行恰好 200 ms 的平滑融合；夹爪仍按离散策略值和既有确认语义处理。每个实际目标仍经
速度、加速度、关节限位、TCP 地面高度和机器人健康检查。

任何异常立刻按 `Ctrl+C`；若有碰撞风险或姿态异常，优先使用实体急停。执行结束后先保存并检查
`autonomy_runs/run_*/events.jsonl`，再决定是否重复执行。

### 同时录制运行包（只增加一个参数）

如需在同一次真机推理/下发中记录模型预测、实际关节执行点和双相机 JPEG，只需在上面的真机命令
末尾增加 `--record-runtime-package`：

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --models "$SMOLVLA_MODELS" \
  --execute --confirm-fixed-task \
  --record-runtime-package
```

这仍是**真实机械臂下发**，只应由现场操作员在第 1、2、3 节通过并确认场景、急停和示教器状态后
手动启动。运行包默认写入 `/media/kaly-guo/gello_data/smolvla_diagnostics`；双相机 JPEG 仅在每轮
推理完成时保存，预计占用约 30–120 MB/min。启动前确认该路径可写且空间充足。

## 4. 查看录制结果（离线只读）

停止真机执行后，以下命令只读取最新运行包并把分析报告写入 `/tmp`；不会连接或控制 RTDE、相机、
夹爪或推理工作进程。`measured_q` 经正运动学重建的是实际 `gripper_pinch` TCP，坐标为真实 UR5e
`base_link`，单位为米。

```bash
export RUN=$(ls -dt /media/kaly-guo/gello_data/smolvla_diagnostics/run_* | head -1)
export REPORT="/tmp/$(basename "$RUN")_analysis_$(date +%s%N)"
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python \
  -m smolvla_edge_deploy.edge.analyze_runtime_package \
  --run "$RUN" --output "$REPORT"
eog "$REPORT/tcp_trajectory.svg"
eog "$REPORT/joint_tracking.svg"
```

图和数值的含义：

1. `tcp_trajectory.svg`：黑线是由 RTDE 实测关节角重建的实际 TCP 路径；绿色圆点是开始点，红色
   圆点是结束点。上排为 XY、XZ、YZ 三个等比例投影；下排分别是 X、Y、Z 随时间的变化。若末端
   循环往复，通常会在投影中形成反复折返，并在时间曲线中出现规律性的上/下摆动。
2. `joint_tracking.svg`：每行一个关节。蓝线 `policy blended` 是块间融合后的策略目标（安全过滤前），
   橙线 `safety filtered` 是经过速度、加速度、限位和地面检查后的下发目标，绿线 `RTDE measured`
   是机械臂实际关节角。蓝线已往复说明策略/块衔接是来源；蓝线平稳而橙线新增往复才说明安全过滤
   路径引入了变化；蓝、橙线均平稳而只有绿线明显往复，则更像机械臂跟踪或外部扰动。
3. `summary.json`：记录样本数、时长、TCP 起终点、总路径长度、每周期 TCP 位移/速度，以及滤波
   目标与实测关节角的平均、95% 和最大绝对误差。可用 `cat "$REPORT/summary.json"` 查看。

如需查看原始文件结构和数值数组：

```bash
find "$RUN" -maxdepth 2 -type f | sort
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python - "$RUN" <<'PY'
import json, numpy as np, sys
root = sys.argv[1]
print(json.load(open(root + "/summary.json")))
print(np.load(root + "/inference.npz")["raw_action_chunk"].shape)
print(np.load(root + "/control.npz")["filtered_joint_target"].shape)
PY
```

## 5. 闭环往复诊断（仅由操作员手动短时执行）

仅当第 1、2 节通过后，才可在**相同初始姿态**下逐条运行以下三个短时真机试验。每次开始前确认
急停可触及；任一异常立即按 `Ctrl+C`，有碰撞风险时优先实体急停。下面的命令不会自动执行，也不应
由脚本、定时器或远程会话代为启动；操作员只在现场确认后手动运行一条，并在停止、归位和审计完成前
不得开始下一条。

随机基线（保留默认每次随机扩散噪声）：

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --models "$SMOLVLA_MODELS" --execute --confirm-fixed-task
```

固定噪声（只改变扩散噪声，使用 seed 0）：

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --models "$SMOLVLA_MODELS" --execute --confirm-fixed-task \
  --fixed-diffusion-noise-seed 0
```

伺服保持（只改变下发模式；夹爪被禁用）：

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --models "$SMOLVLA_MODELS" --execute --confirm-fixed-task \
  --diagnostic-servo-hold
```

每次停止后，筛选该次日志的 `inference_result`、`dispatch` 和 `servo_hold_dispatch`：

```bash
latest=$(ls -dt autonomy_runs/run_* | head -1)
rg -n '"event": "(inference_result|dispatch|servo_hold_dispatch)"' \
  "$latest/events.jsonl"
```

判读：随机基线与固定噪声之间若往复明显减弱，优先怀疑采样随机性；两者均往复而保持模式稳定，优先
怀疑动作块调度/下发闭环；保持模式仍异常则停止执行并检查机器人、传感器和安全链路。保持模式只能出现
`servo_hold_dispatch`，不得把它的结果当作正常 `dispatch` 动作执行的证据。

## 禁止事项

- 不要跳过步骤 1 或步骤 2 直接使用 `--execute`。
- 不要把 `cam1`/`cam2` 交换，也不要在未重新训练的情况下移动两台相机。
- 不要手工调用 `servoJ` 或绕过 `RealBackend.step()` / `SafetyFilter`。
- 不要提交 `smolvla_edge_deploy/onnx/` 权重或 `autonomy_runs/` 运行日志到 Git。
