# SmolVLA 闭环往复运动诊断设计

日期：2026-08-05

状态：诊断代码与离线验证已完成；待操作者控制的真机验证。

## 背景与证据

真机审计已证明 200 ms 动作块融合消除了块边界的单 tick 尖峰，但仍出现大幅、约 1.1–1.6 Hz 的循环往复。
该频段同时存在于 `filtered_joint_target` 和 RTDE 实测关节位置，说明往复目标在进入 RTDE 前已经产生；
不是 `servoJ` 自发产生的微小跟踪抖动。每次重新推理时，候选目标相对当前姿态的方向也频繁反向。

当前推理工作进程在每次 `compute_action_chunk` 调用都让 runtime 重新绘制 diffusion noise。固定参考观测的离线
对照显示：复用同一 noise 时输出逐位相同；重新采样时，240 ms 动作点的最大关节差中位为 1.15°、P95 为
1.73°。这说明随机重采样是可隔离的变量，但尚未证明它单独解释全部大幅往复。

## 目标

在不改变默认策略行为、安全边界或模型权重的前提下，提供两种可复现的诊断运行，并为每个已发布推理块记录
完整的数值时序来源：

1. 可选地在一个 worker 生命周期内复用同一标准正态 diffusion noise。
2. 可选地禁用策略动作源，但仍以 50 Hz 经 `RealBackend.step()` 对启动时的关节目标持续发送 `servoJ` 保持命令。
3. 审计每个推理块所用的相机采集时间、请求时间、输入状态、noise 模式以及关键延迟。

## 非目标

- 不把默认随机 diffusion 推理改为确定性推理。
- 不直接调用 `servoJ`，不绕过 `RealBackend.step()`、`SafetyFilter`、floor veto 或现有健康检查。
- 不修改训练动作时间语义、50 Hz 控制周期、200 ms 动作块融合或夹爪确认协议。
- 不在本次实施时间集成、相机重标定、state/action 归一化修复或 `servoJ` 参数调整；诊断结果决定后续单一修复。

## 命令行接口

在现有 `smolvla_edge_deploy.edge.autonomy` 命令中新增两个默认关闭的开关：

```text
--fixed-diffusion-noise-seed INT
--diagnostic-servo-hold
```

省略 `--fixed-diffusion-noise-seed` 时，保持当前行为：每次推理绘制新的 noise。提供该参数时，worker 启动后以
该 seed 生成一份 `[1, 50, 32]` 的 `float32` 标准正态数组，并把同一数组传给本次进程内所有
`compute_action_chunk` 调用。它只改变 noise，绝不复用图像、状态、动作块或时间戳。

`--diagnostic-servo-hold` 可在 dry-run 或已经提供 `--execute --confirm-fixed-task` 时使用。它保留相机、CUDA
worker、RTDE 生命周期与 50 Hz 主循环，以保留正常运行的调度负载；但是忽略全部策略结果，并在 arming 时捕获
经安全滤波器初始化的六维关节目标。后续每帧都通过 `backend.step(hold_target, None)` 发送该不变目标。第七维
夹爪永远为 `None`，不会打开、关闭或更新策略夹爪状态。

这样，`diagnostic-servo-hold` 测试的并非现有 watchdog-only `backend.hold()` 路径，而是实际策略运行所用的
RTDE/SafetyFilter/servoJ 下发路径；它能将策略目标源从底层控制链路中移除。

## 数据流与审计

`InferenceResult` 增加只读来源字段：`requested_ns`、两路 `captured_ns`、用于推理的七维 `input_state`，以及
`fixed_diffusion_noise_seed`（无固定 noise 时为 `None`）。共享内存 mailbox 已经带有这些值，worker 在从一致
snapshot 读取时原样随结果返回。

控制器在 `inference_result` 审计事件中写入上述字段，并派生：

- `cam1_age_ns`、`cam2_age_ns`：从 capture 到实际 dispatch 的年龄；
- `camera_skew_ns`：两相机 capture timestamp 的绝对差；
- 现有的 `latency_ns`：从 `observed_ns` 到 dispatch 的总时延；
- `noise_mode`：`"fresh_per_inference"` 或 `"fixed_per_worker"`。

在 `diagnostic-servo-hold` 中，每个 50 Hz 下发写入独立的 `servo_hold_dispatch` 事件，包括固定原始目标、
实测关节位置/速度、SafetyFilter 最终目标、限幅阶段和后端状态。它不伪装成 policy `dispatch`，以便日志分析
不会把两种实验混合。

## 安全与失败行为

- CLI 的 `--execute` 仍必须同时提供 `--confirm-fixed-task`；诊断开关不降低这一门槛。
- 首帧前仍必须通过 CUDA worker ready、RTDE receive、两相机新鲜度与相机时间差门控。任何既有 timeout、输入
  无效、后端拒绝或操作者停止仍按原 fail-closed 方式终止。
- diagnostic servo hold 在启动后从 `last_safe_joint_target` 取目标；该值不合格时才回退到 arming 时 RTDE 测得
  姿态，与现有 scheduler seed 逻辑一致。
- 无论普通策略、固定 noise 或 diagnostic servo hold，所有机械臂命令都只可经 `RealBackend.step()` 进入。

## 测试与验收

离线测试必须先于真机：

1. 同一 seed 产生相同的 worker 固定 noise；未提供 seed 时仍向 runtime 传 `None`，证明默认随机行为未变。
2. CLI 将两个开关、以及 diagnostic 模式下的禁用夹爪，准确传至构造函数；`--execute` 的确认门槛保持。
3. diagnostic servo hold 每个控制 tick 都通过 `backend.step` 发送同一个六维启动目标和 `None` 夹爪，不发布或
   调度策略动作，并产生带 SafetyFilter 数据的 `servo_hold_dispatch` 审计事件。
4. 普通推理结果的审计含输入 state、两个 capture time、request time、noise mode/seed 和派生相机年龄/偏差。
5. 既有 scheduler、controller、worker、backend 和 autonomy CLI 离线套件全部通过。

真机按单变量顺序执行，每次短时、急停可及：

1. 正常随机策略基线；
2. 同场景、相同初始姿态的 `--fixed-diffusion-noise-seed 0`；
3. 同样启动条件的 `--diagnostic-servo-hold`。

若第 3 项仍出现往复，调查 RTDE/硬件或安全滤波；若第 3 项稳定而第 1、2 项不稳定，根因位于策略闭环输入、
时间语义或动作表示。若第 2 项显著优于第 1 项，下一步才设计时间集成；若两者都同样往复，优先检查相机/状态
时序、标定和归一化，而不是继续调噪声或控制频率。
