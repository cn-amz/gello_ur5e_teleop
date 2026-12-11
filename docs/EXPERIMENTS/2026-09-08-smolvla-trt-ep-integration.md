# SmolVLA TensorRT EP 接入记录

日期：2026-09-08  
目标：在不改变 SmolVLA 动作生成、RTC、scheduler 或控制器的前提下，为真机、直接 MuJoCo 和 ROS 2
policy client 提供可选的 ONNX Runtime TensorRT Execution Provider（TRT EP）。

## 已确认的根因

- `smolvla_ur5e` 中的 `onnxruntime-gpu 1.28.0` 已带
  `TensorrtExecutionProvider` 插件，但插件动态依赖 `libnvinfer.so.10` 和
  `libnvonnxparser.so.10`。
- 该环境原先只有 CUDA 13/cuDNN 9，缺少 TensorRT Python binding 与上述 ABI 10 库；因此
  `ort.get_available_providers()` 不能证明 TRT 可以实际加载。
- 旧 `build_engines.py` 写出的原生 plan 文件并不会被 ONNX Runtime 的 `InferenceSession` 直接读取，
  且命名与旧 runtime 检查不一致。部署路径改为 ORT TRT EP 的 engine cache。

## 接入约定

- 默认仍是 `provider: cuda`，没有配置时不改变任何既有运行行为。
- 选择 `provider: trt` 时，provider 顺序固定为
  `TensorrtExecutionProvider → CUDAExecutionProvider → CPUExecutionProvider`。
  worker 会要求两个 ONNX session 都选中 TRT EP，否则 fail-closed。
- cache 和模型并列，按精度隔离：
  - `<onnx>/engines/ort_trt_fp32/`
  - `<onnx>/engines/ort_trt_fp16/`
- 真机/直接 MuJoCo YAML 与 ROS2 policy client 均透传 `runtime_provider`、`trt_fp16`、
  `trt_engine_cache_dir` 至原 `start_inference_worker()`；动作生成和控制逻辑不分叉。

## 当前验证状态

- CUDA/FP32/FP16 配置已解析测试通过。
- runtime provider/cache、worker spawn 参数、真机 CLI、直接 MuJoCo CLI 与 ROS2 client 参数
  回归测试通过。
- edge 全量测试结果：114 通过；另有两项被本沙盒禁止的 `multiprocessing.Manager` socket 阻断，
  以及一项未定义 `models_dir` pytest fixture。它们在 TRT 改动前的基线中已存在。
- 2026-09-08 已在 `smolvla_ur5e` 安装 `tensorrt-cu13`、`tensorrt-cu13-bindings`、
  `tensorrt-cu13-libs` 的 `10.13.3.9` 版本；`import tensorrt` 与 ORT plugin 对
  `libnvinfer.so.10`/`libnvonnxparser.so.10` 的动态链接均通过。
- `tensorrt-cu13-libs 10.13.3.9` 的上游元数据仍声明已废弃、无法构建的
  `nvidia-cuda-runtime-cu13`；环境已具备 `nvidia-cuda-runtime 13.0.96` 与 CUDA 13 toolkit，故在
  SHA-256 校验后以 `--no-deps` 安装该 library wheel。不要尝试把这一废弃占位包构建进环境；以
  `import tensorrt`、`ldd` 与 ORT self-test 作为实际可用性判据。
- 已对 foveated 30k 模型
  `smolvla_edge_pick_banana_gripper_foveated_task_smolvla_50ep_030000steps_7d_rtc_20260819/onnx`
  完成第一次 TRT FP32 离线自检：G1 provider 包含 `TensorrtExecutionProvider`，`self_test PASS`，
  warmup 后一次 chunk 为 `172 ms`，`max|chunk-ref| = 2.60e-04 < 0.02`。首次 engine 构建发生在
  warmup 之前，因此不要以整个首次进程启动时间比较策略延迟。
- FP32 cache 已写入该模型的 `onnx/engines/ort_trt_fp32/`，包括两份面向 RTX 4060（`sm89`）的 ORT
  TensorRT engine；尚未构建 FP16 cache。
- cache 命中后的重启自检同样选中 `TensorrtExecutionProvider` 并通过；warmup 后一次 chunk 为
  `174 ms`，误差保持 `2.60e-04`。因此 foveated 30k 的 FP32 稳定 self-test 区间为 `172–174 ms`。

## 后续验证顺序

1. 使用同一模型目录和对应 FP32 cache 启动 ROS2 policy client，验证仿真闭环和 watchdog 行为。
2. 仅在 ROS2 FP32 闭环稳定后，构建并验证该模型的 FP16 cache。
3. 比较 FP32/FP16 的 warmup 后稳定 chunk 延迟、数值自检与仿真任务行为。
4. ROS2 仿真闭环稳定后，再考虑真机 dry-run；两者不得同时连接执行端。

完整命令和安全门槛见
[SMOLVLA_AUTONOMY_RUNBOOK.md](../SMOLVLA_AUTONOMY_RUNBOOK.md) 与
[ROS2 操作说明](../../../smolvla_ros2_ws/docs/OPERATION.md)。
