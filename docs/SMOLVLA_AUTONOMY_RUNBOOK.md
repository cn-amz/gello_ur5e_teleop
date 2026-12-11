# SmolVLA 自主执行操作指南

适用任务：固定场景中的“香蕉 → 白纸”。`cam1` 固定为腕部 D435i RGB，`cam2` 固定为
外置 RGB；模型输出为 50×7 的关节目标，不能交换相机、改变物体布局或把输出改为末端位姿。

本指南的顺序是：**先验证推理，再启动下发**。前一阶段通过后才进入后一阶段。
两个命令不是两个常驻服务：推理自检结束后退出；下发命令会为本次会话自行创建隔离的 CUDA
推理子进程。

## 0. 一次性准备

本节做两件事：**一次性环境准备**和**选定模型**。模型路径现在优先写在 YAML；使用 YAML
时不需要 export `SMOLVLA_MODELS`。环境变量仍可作为旧命令的兼容方式。

```bash
# 环境准备：与模型无关。若 YAML 已配置 environment.LD_LIBRARY_PATH，可不执行下面两行 export。
conda activate smolvla_ur5e
cd /home/kaly-guo/CodeSpcae/gello_teleop
export SMOLVLA_GPU_LIBS="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$SMOLVLA_GPU_LIBS/cu13/lib:$SMOLVLA_GPU_LIBS/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

当前示例 YAML 的 `environment.LD_LIBRARY_PATH` 会传给后续 spawn 的 CUDA 推理子进程；但
`edge.runtime` 自检是在**当前 Python 进程**加载 CUDA provider，Linux 动态链接器需要在该 Python
启动前就看到库路径。因此第 1 节的自检仍须保留上面的两个 export。自主命令在同一 shell 中紧接着
运行即可复用该环境。

**模型选择（推荐 YAML）。** 修改
`smolvla_edge_deploy/configs/smolvla_autonomy_2hz.yaml` 中的 `models:` 即可换模型；确认该
目录包含 `deploy_config.json`、`norm.npz`、`g1_prefix.onnx` 和 `g2_denoise.onnx`：

```bash
grep '^models:' smolvla_edge_deploy/configs/smolvla_autonomy_2hz.yaml
```

换成其它任意模型的步骤：

1. 找到新模型的输出目录，进入它的 `onnx/` 子目录；**不要**把 YAML 的 `models` 指向模型包
   最外层目录或 checkpoint 目录。
2. 确认该目录里有四个文件：`deploy_config.json`、`norm.npz`、`g1_prefix.onnx`、`g2_denoise.onnx`。
3. 把 YAML 的 `models:` 改成这个 `onnx/` 子目录的绝对路径，再跑上面的 `grep` 验证路径。
4. 是 RTC 还是旧模型**无需手动配置**：启动时端侧读 G2 图的输入签名自动判定，见下面说明。

启动日志出现 `[Autonomy] model_mode=rtc`，表示检测到 `prev_chunk_left_over` 和
`prev_chunk_mask` 两个输入（RTC 模型）；出现 `model_mode=legacy` 表示走旧模型兼容路径。
两种模型下第 1、2、3、6 节的命令完全一样，无需任何改动。

### 推理频率与执行点数（可选 YAML）

控制/servo 循环固定为 50 Hz；默认每个控制点提交一次最新观测。若希望模型以 2 Hz 推理，
使用 [`smolvla_autonomy_2hz.yaml`](../smolvla_edge_deploy/configs/smolvla_autonomy_2hz.yaml)：

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --config smolvla_edge_deploy/configs/smolvla_autonomy_2hz.yaml
```

其中 `execution_points: 25` 表示每 25 个 20 ms 控制点（0.5 秒）启动一次推理；机械臂仍
保持 50 Hz 执行。`inference_hz` 与 `execution_points` 必须和 `control_hz` 一致，否则
程序在启动前拒绝配置。YAML 的 `models` 字段指定 ONNX 目录；若命令行同时给出
`--models`，命令行优先。真机执行时在命令末尾继续加 `--execute --confirm-fixed-task`。

执行前确认：香蕉、白纸和两台相机保持训练时的固定布局；UR5e 已上电、`RUNNING`、
`NORMAL`、`Remote Control`；急停可立即触及；工作空间内没有人或障碍物。

### 真机前的 MuJoCo 离线接入（推荐）

如果本次变更涉及 ONNX 模型、相机/状态契约或 action scheduler，先完成
[`SMOLVLA_SIMULATION_RUNBOOK.md`](SMOLVLA_SIMULATION_RUNBOOK.md) 的 MuJoCo 闭环。它使用同一模型、
双 RGB 顺序、7D state/action 和调度器，但**不连接任何硬件，也不替代本指南第 1、2 节**。完成后从
下面第 1 节重新开始真机启动流程；保持默认 `--backend real`，不要把 `--backend sim` 与 `--execute` 混用。

## 1. 先开推理：GPU/ONNX 自检

此命令只加载本地 ONNX 权重并在 RTX 4060 上运行 warmup 与参考输出对比；**不打开相机，
不连接 RTDE，也不发送任何机械臂或夹爪指令**。

```bash
python -m smolvla_edge_deploy.edge.runtime \
  --config smolvla_edge_deploy/configs/smolvla_autonomy_2hz.yaml
```

仅当命令以 0 退出，且出现以下两行后，才进入下一步：

```text
[runtime] warmup done
[runtime] self_test PASS
```

出现 CPU fallback、`self_test` 失败或 CUDA provider 缺失时，停止操作并排查环境；不要启动
下发程序。

### TensorRT 对比（先 FP32，后 FP16）

TensorRT 是 CUDA 默认路径之外的显式对比项，不会因为安装了 TensorRT 自动启用。使用的
环境仍是 `smolvla_ur5e`，并且必须先完成上面的 CUDA 自检。TensorRT 由 ONNX Runtime
的 `TensorrtExecutionProvider` 执行，`CUDAExecutionProvider` 保留为不支持子图的回退。

当前 `onnxruntime-gpu 1.28.0` 的 TRT EP 需要 TensorRT ABI 10；安装固定使用 CUDA 13 的
`10.13.3.9`。其 library wheel 约 2.74 GB，在终端中以下下载命令可中断后续传：

```bash
source /home/kaly-guo/anaconda3/bin/activate smolvla_ur5e
mkdir -p /tmp/smolvla-trt-wheels
curl -fL -C - --retry 20 --retry-delay 10 \
  --output /tmp/smolvla-trt-wheels/tensorrt_cu13_libs-10.13.3.9-py2.py3-none-manylinux_2_28_x86_64.whl \
  https://pypi.nvidia.com/tensorrt-cu13-libs/tensorrt_cu13_libs-10.13.3.9-py2.py3-none-manylinux_2_28_x86_64.whl
sha256sum /tmp/smolvla-trt-wheels/tensorrt_cu13_libs-10.13.3.9-py2.py3-none-manylinux_2_28_x86_64.whl
# 预期：19a54f2106f7d9496433a01a596fa4e363f58901110306abe1ce7b6e9617c6a7
python -m pip install --no-user --no-deps \
  /tmp/smolvla-trt-wheels/tensorrt_cu13_libs-10.13.3.9-py2.py3-none-manylinux_2_28_x86_64.whl
python -m pip install --no-user --no-deps --extra-index-url https://pypi.nvidia.com \
  'tensorrt-cu13-bindings==10.13.3.9' 'tensorrt-cu13==10.13.3.9'
python -c 'import tensorrt as trt; print(trt.__version__)'
```

最后一行必须输出 `10.13.3.9` 后才能继续；不要混装 TensorRT 11，因为本环境的 ORT 插件
查找的是 `libnvinfer.so.10`。安装完成后重新打开终端，再进入下面的 FP32 比较步骤。
这里的 `--no-deps` 用于避开该固定 NVIDIA library wheel 中已废弃、无法构建的
`nvidia-cuda-runtime-cu13` 别名；本环境已安装实际的 CUDA 13 runtime。后续 provider/self-test 是最终
可用性门槛。

两份配置与 CUDA 的 `smolvla_autonomy_2hz.yaml` 位于同一目录，模型与 2 Hz 节奏完全相同：

| 精度 | 配置 | ORT engine cache |
| --- | --- | --- |
| FP32 | `smolvla_autonomy_2hz_trt_fp32.yaml` | `<onnx>/engines/ort_trt_fp32/` |
| FP16 | `smolvla_autonomy_2hz_trt_fp16.yaml` | `<onnx>/engines/ort_trt_fp16/` |

不要使用旧的 `build_engines.py` 输出作为此运行路径的输入：它生成的是 TensorRT 原生 plan，
而本运行时使用的是 ORT TensorRT EP 的 engine cache。首次执行下列**只推理自检**命令会在
相应 cache 目录生成可复用的 ORT engine；CUDA、驱动、TensorRT 版本或 ONNX 改变后应删除
对应 cache 并重新验证。

```bash
# 先做 FP32：不打开相机、不连接 RTDE、不发送机械臂命令。
python -m smolvla_edge_deploy.edge.runtime \
  --config smolvla_edge_deploy/configs/smolvla_autonomy_2hz_trt_fp32.yaml

# FP32 自检通过后才做 FP16。
python -m smolvla_edge_deploy.edge.runtime \
  --config smolvla_edge_deploy/configs/smolvla_autonomy_2hz_trt_fp16.yaml
```

每次必须同时看到 `G1 providers` 含 `TensorrtExecutionProvider` 与
`[runtime] self_test PASS`；否则 TRT 没有被选中或精度误差不合格，停止在推理阶段，勿启动
自主下发。比较时记录两份配置的 warmup 后 `self_test: one chunk in ... ms`；不要把首次
engine 构建时间当作推理延迟。

## 2. 再开下发：60 秒 dry-run

dry-run 会启动它自己的推理子进程，打开 D435i 与外置相机，连接 UR5e dashboard/RTDE receive，
并在内存中完成 50 Hz 的动作调度与安全过滤。它**不会创建 RTDE control interface，也不会写入
机械臂或夹爪**。

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --config smolvla_edge_deploy/configs/smolvla_autonomy_2hz.yaml
```

不要用 `timeout` 包裹此命令，也不要在模型加载阶段提前按 `Ctrl+C`。等待它自然在 60 秒后以
`runtime_timeout` 结束。`Ctrl+C` 是人工安全退出，会记为 `operator_stop`。

启动门控顺序如下：

1. CUDA 子进程最多有 60 秒完成模型加载和 ONNX 自检；未 ready 前不连接 RTDE。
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
6. RTC 模式下检查 `inference_result` 的 `rtc_used=true` 和
   `inference_delay_steps`；RTC 模式不应依赖 200 ms smoothstep，连续性由模型 prefix guidance
   保证。旧模型则应显示 `rtc_used=false`。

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
过期的前 11–12 点。legacy 模型按观测时刻的全局时间轴插值并进行 200 ms fallback 融合；RTC
模型将未执行的归一化 action prefix 和实测推理延迟传回 G2，由模型完成 overlap guidance，端侧
不再额外 smoothstep。夹爪仍按离散策略值和既有确认语义处理。每个实际目标仍经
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

## 4. 执行结束后的机器人回位

自主执行停止后，先确认控制进程已退出、机器人处于 `NORMAL`，并确认 HOME
路径无人员和障碍物。回位必须使用独立的 `moveJ` 复位脚本；不要用 `servoJ`
或手工发送关节命令。

先做只读预览（连接并读取当前关节，不运动、不操作夹爪）：

```bash
conda activate smolvla_ur5e
cd /home/kaly-guo/CodeSpcae/gello_teleop
python -m teleop.real.reset_robot
```

确认打印的目标为配对的 UR5e HOME：
`[-90°, -90°, -90°, -90°, +90°, 0°]`，且急停在手边后，再执行真实回位。
该命令会以保守默认速度通过 `moveJ` 回 HOME，运动成功后才打开 DH 夹爪：

```bash
python -m teleop.real.reset_robot --execute
```

默认只等待夹爪完全打开最多 5 秒；可按现场情况调整，例如：

```bash
python -m teleop.real.reset_robot --execute --settle 8
```

如果 `moveJ` 失败，脚本不会发送夹爪打开命令；按 `Ctrl+C` 会释放 RTDE 和夹爪连接。
回位完成并确认夹爪张开后，才开始下一次模型执行或录制。

## 5. 查看录制结果（离线只读）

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

## 6. 闭环往复诊断（仅由操作员手动短时执行）

仅当第 1、2 节通过后，才可在**相同初始姿态**下逐条运行以下三个短时真机试验。每次开始前确认
急停可触及；任一异常立即按 `Ctrl+C`，有碰撞风险时优先实体急停。下面的命令不会自动执行，也不应
由脚本、定时器或远程会话代为启动；操作员只在现场确认后手动运行一条，并在停止、归位和审计完成前
不得开始下一条。

稳定基线（默认在一个 worker 生命周期内复用 seed `0` 的扩散噪声）：

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --models "$SMOLVLA_MODELS" --execute --confirm-fixed-task
```

随机重采样对照（只改变扩散噪声；每次推理重新采样）：

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --models "$SMOLVLA_MODELS" --execute --confirm-fixed-task \
  --fresh-diffusion-noise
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

判读：若随机重采样对照比稳定基线明显更差，说明已隔离出扩散采样造成的执行抖动；保持稳定基线作为正常
执行配置。两者均往复而保持模式稳定时，优先怀疑策略闭环输入、时间语义或动作表示；保持模式仍异常则
停止执行并检查机器人、传感器和安全链路。保持模式只能出现
`servo_hold_dispatch`，不得把它的结果当作正常 `dispatch` 动作执行的证据。

## 禁止事项

- 不要跳过步骤 1 或步骤 2 直接使用 `--execute`。
- 不要把 `cam1`/`cam2` 交换，也不要在未重新训练的情况下移动两台相机。
- 不要手工调用 `servoJ` 或绕过 `RealBackend.step()` / `SafetyFilter`。
- 不要提交 `smolvla_edge_deploy/onnx/` 权重或 `autonomy_runs/` 运行日志到 Git。
