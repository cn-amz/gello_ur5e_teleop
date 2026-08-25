# RTC 导出说明（包内附注）

本包为**真 RTC**（Real-Time Chunking）模型：`g2_denoise.onnx` 比普通版本多两个必填输入
`prev_chunk_left_over` + `prev_chunk_mask`，引导逻辑**烘焙进 ONNX 图内**，端侧无需在
Python 里补任何梯度。

## 这次 A/B 尝试的结论

| 尝试 | 结果 |
|---|---|
| A：dynamo 导出 trace backward（真 JVP） | **成功**（16s 导出）。但发现没必要 |
| B：纯张量解析式（identity correction） | **成功**，且与 A **逐位相同**（max_abs_diff = 0.0） |

**关键发现**：lerobot 的 `RTCProcessor.denoise_step` 里 `v_t` 在 `x_t.requires_grad_(True)`
**之前**计算，因此 `x1_t = x_t - time*v_t` 对 `x_t` 的雅可比恒等于单位阵，`autograd.grad`
算出来的 correction **恒等于 `err`**。所以"真 RTC"就是纯张量公式：

```
x1_t     = x_t - time*v_t
err      = (prev_chunk_left_over - x1_t) * prev_chunk_mask      # mask=0 => 引导关闭
v_guided = v_t - gw(time) * err
```

两个实现输出**逐位一致**（0.0）。包内采用**纯张量形式**（`guidance_impl:
"identity_correction"`）：图里没有 autograd，TensorRT 转换最稳，与 lerobot 训练侧推理
**完全等价**，不需要重标定 `guidance_weight`。

## 输入契约（`rtc.g2_extra_inputs` 为准）

| 输入 | 形状 | 语义 |
|---|---|---|
| `prev_chunk_left_over` | [1,50,32] fp32 | 上一 chunk **归一化**未消费动作，不足 50 行由 edge pad 零到 50 |
| `prev_chunk_mask` | [1,50] fp32 | lerobot 前缀权重 `ones(delay) ++ linspace(1,0,horizon-delay+2)[1:-1] ++ zeros(50-horizon)`，horizon=10；**全零 = 引导关闭**（无上一 chunk / 首次推理） |

`inference_delay` **不是图输入**——它由端侧 `LatencyTracker` 实测后用于构建
`prev_chunk_mask`（`edge/rtc_compat.py::build_prefix_mask`）。可选输入
`guidance_weight`/`execution_horizon` 未导出，端侧传入会被 `rtc_support()` 忽略，属正常。

## 验证结果（训练侧 GPU A800 / ONNX CPU fp32）

- 纯张量 mask 形式 vs `model.sample_actions(..., inference_delay=5, prev_chunk_left_over=...)`
  参考：`max_abs_diff = 2.4e-07`（fp32 舍入级）
- autograd wrapper vs 纯张量形式：`0.0`（恒等式证明）
- 导出图 ONNX CPU 跑 G1+G2 10 步去噪 vs eager：`max_abs_diff = 3.2e-05` → **PASS**
- 端侧回归：17 fast + 1 slow（legacy self_test）测试全绿；`rtc_support()["model_rtc"]==True`

## 与 lerobot RTC 的映射（端侧不需要动）

- `max_guidance_weight=10`、`execution_horizon=10`、LINEAR 前缀调度均为导出期常量，
  已烘焙。
- 首次推理（无 prev）：edge 传全零 mask → 引导关闭 → 纯 chunk，与 lerobot 首次推理一致。
- 真 RTC 模式下**端侧不做输出插值**（smoothstep 只用于 `rtc.enabled=false` 的 fallback）。

## 注意事项

- `g2_denoise.onnx` 已内联（无外部 `.data` 文件），1 个文件 405MB。
- 训练/数据来源、sha256 见 `deploy_config.json`（唯一权威）。
