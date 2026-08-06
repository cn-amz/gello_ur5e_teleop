# SmolVLA 真机运行包录制设计

日期：2026-08-06

状态：已确认设计；尚未实现。

## 背景

当前 `events.jsonl` 已能记录推理与控制审计，但不足以复盘大幅闭环往复：它不保存完整的
`[50, 7]` 模型动作块，也无法将每次模型预测精确关联到其实际输入的双目图像。把两路 RGB
按相机回调频率直接写盘会产生大量无关帧，且把 JPEG 编码或磁盘 I/O 放进 50 Hz 控制线程会
给真机控制增加不可接受的抖动来源。

本设计提供一个默认关闭的、单次自主运行对应一个目录的诊断包。它保存模型预测、每个控制
tick 的目标/实测状态，以及按**实际推理输入**采样的 RGB 对，用于离线判断往复首先出现于模型
输出、调度/安全过滤，还是机械臂跟踪。

## 目标

1. 每个被 worker 实际消费的观测都能以稳定 `request_id` 关联：双目 RGB、输入 state、两路
   capture time、推理时间和完整原始动作块。
2. 每个普通策略或 diagnostic-servo-hold 的 50 Hz 下发都记录原始目标、调度/融合目标、
   SafetyFilter 输出、RTDE 实测 `q/dq` 与结果状态。
3. JPEG 编码、磁盘写入和压缩不得阻塞 50 Hz 控制循环，也不得改变默认未录制运行。
4. 录制启动失败必须发生在 arming/连接真机之前；运行中录制变慢或失败只能降级录制，绝不
   放宽既有安全行为或阻塞下发。

## 非目标

- 不记录每一帧相机回调，也不写原始无压缩 RGB 视频。
- 不修改模型权重、推理频率、50 Hz 控制周期、动作块融合、SafetyFilter、RTDE 参数或夹爪协议。
- 不自动分析或绘图；本次先生成可由 NumPy/JSON 工具读取的、完整且带时间关联的包。
- 不替代既有 `autonomy_runs/run_*/events.jsonl` 审计日志。

## 命令行接口

在 `smolvla_edge_deploy.edge.autonomy` 增加两个默认关闭的选项：

```text
--record-runtime-package
--runtime-package-root PATH
```

- `--record-runtime-package` 缺省时不创建目录、不复制图像、不启动额外写线程，当前行为不变。
- 启用后根目录默认为 `/media/kaly-guo/gello_data/smolvla_diagnostics`。每次运行创建
  `run_<time_ns>` 子目录。
- `--runtime-package-root` 仅改变父目录，便于 dry-run 写往临时盘；真机建议保持默认外置数据盘。
- JPEG 固定为 RGB、quality 80，不增加质量/帧率调参项。图像只在实际模型推理完成一块时记录，
  而非在 50 Hz 控制 tick 或相机回调时记录。

启用录制时，父进程先创建并检查目录可写，然后才启动 worker、相机 arming 或 RTDE。目录创建失败会
在任何 worker/相机/RTDE 生命周期前退出；worker 图像写线程初始化或编码依赖不可用则通过既有 worker
ready 门控报错，必定早于 `backend.connect()`/`engage()`；两种情况都不得进入真机执行。

## 包结构与数据格式

```text
<runtime-package-root>/run_<time_ns>/
  manifest.json
  inference.npz
  control.npz
  events.jsonl
  image_summary.json
  summary.json
  frames/
    cam1/<request_id>.jpg
    cam2/<request_id>.jpg
```

`manifest.json` 在开始时写入 schema version、包创建时间、CLI 模式（dry-run / execute /
servo-hold）、模型/控制配置、JPEG 参数和文件语义。它不写入模型权重或绝对用户主目录。

`inference.npz` 为每个 worker 实际完成的推理块存放等长数组：

- `request_id`；`observed_ns`、`requested_ns`、`cam1_captured_ns`、`cam2_captured_ns`、
  `started_ns`、`finished_ns`；
- `input_state`，形状 `[N, 7]`；
- `raw_action_chunk`，形状 `[N, 50, 7]`，为模型未调度、未安全过滤的 `float32` 输出；
- `fixed_diffusion_noise_seed`（未固定时以明确的缺失值表示）；
- `image_enqueued` 和预期相对路径 `frames/cam{1,2}/<request_id>.jpg`。

`control.npz` 每行对应一个经过 backend 路径的控制事件，包含事件类型、单调时钟 timestamp、
block/action 时间信息、原始模型动作、动作块插值/融合目标、SafetyFilter 最终关节目标、RTDE 实测
关节位置/速度、下发结果和关键布尔状态。字段不适用于某事件（例如 servo hold 的模型动作）时用
NaN 或显式有效位，而非伪造数值。

`events.jsonl` 是同一运行的可读时间线，保留控制事件的 filter/hold/reject 原因、后端状态、
队列投递结果及 inference-control 关联，供快速 `rg`/jq 检查。它不重复写入整块 `[50,7]` 数值；
完整动作块只保存在 `inference.npz`。

`image_summary.json` 由推理 worker 写入，报告已写、因队列满跳过、因编码/写盘错误失败的每路图像
数量。`summary.json` 在停止时由父进程写入，报告数值事件、各类记录丢失和关闭状态。分析时以
`image_enqueued` 和 `image_summary.json` 判断某张期望 JPEG 是否实际可用；图像丢失不使对应的
数值推理记录失效。

## 精确关联与进程边界

共享观测 mailbox 增加父进程递增的 `request_id`，并把它和 RGB/state/timestamp 一起作为一致
snapshot 的一部分。worker 从 mailbox 取到最新完整 snapshot 后，将相同 `request_id` 返回在
`InferenceResult` 中。

worker 已为推理从共享内存取得本次 RGB 数组。推理成功后，它将这对**同一 snapshot**的 RGB
数组和 `request_id` 以非阻塞方式放入 worker 内部的有界图像写队列。该队列的后台线程完成 JPEG
编码和 `frames/` 写入；控制父进程从不接收或复制 RGB，也不等待 JPEG 结果。这样记录的图像正是
模型输入，而不是“最接近的一帧”或事后猜测的相机帧。

父进程从 `InferenceResult` 获取完整动作块及来源时间，并将小型数值记录投给自己的有界 runtime
package writer。控制器在每次正常 dispatch、hold 或 servo-hold dispatch 后投递对应数值事件。父
writer 在后台积累数值并在安全停止后写出 `.npz` 与 `events.jsonl`；它不会在控制 tick 内压缩或
同步写盘。

两条写路径只共享包根目录，写入互不重叠的文件：worker 只写 `frames/` 和
`image_summary.json`，父进程只写 manifest、数值文件、事件文件和 summary。关闭顺序为：先停止
worker 并等待图像队列 drain，再关闭父数值 writer，确保 summary 不早于 worker 的图像总结。

## 背压、失败和安全语义

- 图像队列固定上限（实现时为一个小的有界值，例如 8 对）。满时 `put_nowait` 失败，立即增加
  dropped 计数并继续推理/控制；不得等待队列可用。
- 数值 writer 也使用有界非阻塞队列。极端写盘拥塞时记录 `dropped_events`，控制线程仍继续执行。
- 后台 JPEG/数值写入异常被捕获并记录到各自 summary/events；之后关闭该条记录能力，不传播异常
  到机械臂控制线程。
- 图像线程只处理 worker 已拥有的推理输入数组；不在相机回调、mailbox 锁内或 RTDE 线程写文件。
- 任何既有 sensor freshness、inference timeout、SafetyFilter、floor veto、夹爪确认、RTDE 拒绝
  和操作者停止语义均不变。运行包不能调用 `servoJ`，也不能绕过 `RealBackend.step()`。

这一区分很关键：**启动前不可记录是启动失败；运行中无法持续记录是诊断数据降级，绝不是控制
状态改变。**

## 分析方式

按 `request_id` 将 `inference.npz` 的预测块、`frames/` 图像对和 `control.npz/events.jsonl` 的
后续 dispatch 对齐。首先比较：

1. 连续推理块的同一未来时刻/首个可执行点是否已反向；
2. raw 模型动作、融合目标与 SafetyFilter 最终目标中哪一层首次出现反向；
3. 最终目标变化到 RTDE `q/dq` 变化的延迟和幅度；
4. 反向是否与相机 capture age/skew、input state、fixed-noise 模式或 floor/hold 事件相关。

若 raw chunk 已往复，优先排查策略闭环输入、时间语义、相机/状态对齐或归一化；若 raw 稳定而
融合/过滤输出往复，排查 scheduler/SafetyFilter；若最终目标稳定而实测往复，才转向 RTDE、机械臂或
环境链路。

## 测试与验收

实施前先添加失败测试，再实现：

1. CLI 默认关闭；开启时准确传入根目录，目录不可创建时在任何设备生命周期前失败；worker 图像初始化
   失败时不得调用 `backend.connect()` 或 `engage()`。
2. mailbox 到 `InferenceResult` 的 `request_id` 保持一致；普通与固定-noise 路径均不改变现有来源字段。
3. worker 图像 writer 使用 fake RGB 写出按 `request_id` 命名的两张 JPEG；队列满和编码错误只计数，
   不阻塞或使 worker 失败。
4. 父 recorder 将完整 `[50,7]` raw chunk、输入 state、时间戳和 image enqueue 状态写入
   `inference.npz`；普通 dispatch 与 servo-hold 都写入 `control.npz`/时间线。
5. writer 的数值队列满、图像丢失和关闭顺序都有确定的 summary；默认模式不创建运行包。
6. 既有 worker、controller、scheduler、autonomy CLI、teleop backend 套件和 `git diff --check` 均通过。

真机验收只在离线测试通过后进行：操作者以 `--record-runtime-package` 运行短时固定噪声或随机基线，
停止后确认包包含 `summary.json`、推理 raw chunks、50 Hz control 样本和可匹配 JPEG 对。若发生风险，优先
实体急停；录制不是继续运行的理由。
