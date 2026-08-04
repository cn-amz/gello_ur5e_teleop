# Space 接入触发录制设计

## 目标

将 `--record-dir` 的原始数据边界改为“首次遥操接入成功后才开始”。程序启动时可继续
打开双相机预览，但不创建 `session_*` 目录、不写入图像或状态；一条保存的 session
对应一次成功开始并由 `Ctrl+C` 结束的示范。

## 行为

1. `--record-dir` 启动后，D435i 与外置相机在后台启动。若指定 `--camera-preview`，
   用户可在等待接入时确认两路画面。
2. 图像回调在 recorder 尚未创建时只供预览，不保存帧。
3. 当 `Space`（`--target mirror`）或 `Enter`（`--target real`）请求通过对齐检查、
   即将进入 RAMPING 时，创建 `SessionRecorder`、保存两台相机元数据、启动硬件状态
   采样器，然后接入机械臂。
4. 若 GELLO 未对齐、没有读取或 recorder/状态采样器初始化失败，则拒绝接入；不会创建
   部分或缺相机的 session。
5. `Esc`/`x` 只使机械臂回到 WAITING，不停止本条 recorder；再次接入仍属于同一条
   session。`Ctrl+C` 或正常退出停止 recorder，并写入 `summary.json`。
6. 从未成功接入时退出不产生 `session_*` 目录。

## 架构

`GelloTeleop` 把现有 `start_recording()` 拆为两个阶段：

- `prepare_recording(output_root, external_camera, preview)`：保存录制配置并启动相机流；
  不创建 `SessionRecorder`。
- `start_recording()`：只在接入成功路径调用，创建 `SessionRecorder`、写入相机元数据并
  启动 `HardwareStateSampler`。调用前必须已具备两路相机流。

`main()` 对 `--record-dir` 调用 `prepare_recording()`；主循环接入状态机在调用
`backend.engage()` 前调用 `start_recording()`。这样首个遥操 tick 已属于该 session，且
录制初始化失败不会启动机械臂。

## 测试与文档

离线测试覆盖：准备阶段不构造 recorder；成功接入时只启动一次 recorder；准备或启动
录制失败时拒绝接入；从未接入时 shutdown 不创建 session。快速采集与数据格式说明更新
为“Space/Enter 成功接入开始录制，Ctrl+C 结束保存”。
