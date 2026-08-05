# SmolVLA 闭环往复运动诊断 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改变默认策略或安全边界的前提下，交付固定 diffusion noise、真实 servoJ 保持诊断和可追溯的推理输入时序审计。

**Architecture:** worker 可在启动时创建一份固定 `float32` noise，并把输入 observation 的数值来源随 `InferenceResult` 返回。控制器把它们写入现有异步审计。独立的 `diagnostic_servo_hold` 保留相机、worker、RTDE、SafetyFilter 和 50 Hz 负载，但忽略模型动作，以 arming 时安全目标调用 `backend.step(target, None)`。

**Tech Stack:** Python 3.12、NumPy、multiprocessing shared memory、ONNX Runtime CUDA、UR RTDE、现有自包含 assertion 测试。

## Global Constraints

- 默认 CLI 必须保持每次推理重新采样 noise；仅 `--fixed-diffusion-noise-seed INT` 激活固定 noise。
- 所有真实或诊断关节命令必须通过 `RealBackend.step()` 与既有 `SafetyFilter`；不得直连 `servoJ` 或绕过 floor veto。
- `--diagnostic-servo-hold` 必须保留相机、CUDA worker、RTDE 生命周期和 50 Hz 主循环，但禁止所有夹爪命令与状态更新。
- `--execute` 始终要求 `--confirm-fixed-task`，dry-run 不得创建 RTDE control interface。
- 不新增 pytest 依赖；使用现有自包含 `__main__` 测试运行器。
- 不改变 50 Hz 模型时间语义、200 ms 动作块融合、模型权重、action normalization 或默认随机性。

---

### Task 1: 固定 noise 与推理输入来源契约

**Files:**
- Modify: `smolvla_edge_deploy/edge/autonomy_types.py:35-41`
- Modify: `smolvla_edge_deploy/edge/inference_worker.py:228-360`
- Modify: `smolvla_edge_deploy/edge/test_inference_worker.py:1-306`

**Interfaces:**
- Consumes: `InferenceRequest.observation` 的两个 capture timestamp、七维 state、`observed_ns` 和 `requested_ns`。
- Produces: `InferenceResult` 的 optional `requested_ns`、`cam1_captured_ns`、`cam2_captured_ns`、`input_state`、`fixed_diffusion_noise_seed` 字段。
- Produces: `FixedDiffusionNoise(seed, chunk, max_action_dim).for_inference()`；seed 为 `None` 返回 `None`，否则总是同一份 noise。
- Produces: `start_inference_worker(models_dir: Path, fixed_diffusion_noise_seed: int | None = None)`。

- [ ] **Step 1: 写失败测试**

在 `test_inference_worker.py` 导入 `FixedDiffusionNoise`，增加：

```python
def test_fixed_diffusion_noise_reuses_one_float32_sample_per_worker():
    source = FixedDiffusionNoise(seed=7, chunk=50, max_action_dim=32)
    first = source.for_inference()
    second = source.for_inference()
    assert first is second
    assert first.shape == (1, 50, 32)
    assert first.dtype == np.float32
    assert np.array_equal(first, FixedDiffusionNoise(7, 50, 32).for_inference())


def test_fresh_diffusion_noise_source_preserves_runtime_default_sampling():
    assert FixedDiffusionNoise(None, 50, 32).for_inference() is None
```

再写一项 `InferenceResult` 构造测试，断言结果保存 `requested_ns=104`、两个 capture time、七维 input state 和 seed。

- [ ] **Step 2: 确认失败**

Run:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_inference_worker.py
```

Expected: FAIL，原因为无法导入 `FixedDiffusionNoise`；不是 CUDA 或硬件错误。

- [ ] **Step 3: 最小实现**

在 `inference_worker.py` 添加下列独立类；不改 `runtime.py`：

```python
class FixedDiffusionNoise:
    def __init__(self, seed, chunk, max_action_dim):
        self.seed = seed
        self._noise = None if seed is None else np.random.default_rng(seed).standard_normal(
            (1, chunk, max_action_dim), dtype=np.float32
        )

    def for_inference(self):
        return self._noise
```

让 `_worker_main` 和 `start_inference_worker` 接收可选 seed。runtime self-test 后按 `runtime.CHUNK`、`runtime.MAX_ACTION_DIM` 创建 source，并在每个调用显式传入 `noise=noise_source.for_inference()`。扩展 `InferenceResult`；worker 从 request 原样填入时间戳、`state.copy()` 和 seed。所有新 dataclass 字段默认 `None`，避免旧离线 fixtures 回归。

- [ ] **Step 4: 验证通过**

Run:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_inference_worker.py
```

Expected: `PASS inference worker lifecycle`；无 `--models` 时只运行 offline assertions。

- [ ] **Step 5: 提交**

```bash
git add smolvla_edge_deploy/edge/autonomy_types.py smolvla_edge_deploy/edge/inference_worker.py smolvla_edge_deploy/edge/test_inference_worker.py
git commit -m "feat: trace inference inputs and fixed noise"
```

### Task 2: 控制器 servoJ 保持模式与审计

**Files:**
- Modify: `smolvla_edge_deploy/edge/controller.py:31-360`
- Modify: `smolvla_edge_deploy/edge/test_controller.py:1-980`

**Interfaces:**
- Consumes: Task 1 的 optional `InferenceResult` 来源字段和 `BackendStepResult` 的最终 target、clamp、reason。
- Produces: `AutonomyController(..., diagnostic_servo_hold: bool = False)`。
- Produces: `inference_result` 审计来源字段和 `servo_hold_dispatch` 事件。

- [ ] **Step 1: 写失败测试**

在 `test_controller.py` 增加：

```python
def test_diagnostic_servo_hold_uses_step_with_one_seeded_target_and_no_gripper(tmp_path):
    backend = FakeBackend()
    controller = AutonomyController(
        backend=backend, frames=ReadyFrames(), worker=FakeWorker(valid_result()),
        state_reader=lambda: np.zeros(7, np.float32), mode=RunMode.EXECUTING,
        audit_root=tmp_path, diagnostic_servo_hold=True,
    )
    assert controller.run(max_ticks=3) == "tick_limit"
    assert len(backend.steps) == 3
    assert all(np.array_equal(step[1], np.zeros(6)) and step[2] is None for step in backend.steps)
    assert backend.holds == []
    assert [e["event"] for e in _read_events(tmp_path)].count("servo_hold_dispatch") == 3
```

再写普通 policy result 审计测试，使用完整 Task 1 结果，断言 event 有 `noise_mode == "fixed_per_worker"`、input state、camera times、age 和 skew；旧 fixture 则为 `"fresh_per_inference"`。

- [ ] **Step 2: 确认失败**

Run:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_controller.py
```

Expected: FAIL，构造函数未接受 `diagnostic_servo_hold` 或没有 `servo_hold_dispatch`。

- [ ] **Step 3: 最小实现**

在构造函数保存该 flag 和 `_servo_hold_target = None`。WAITING → ARMED 时，复用已验证 `safe_target`，将其 copy 保存为 hold target。主循环仍 submit observation、检查 worker 与 timeout；但诊断模式跳过 `scheduler.publish()` 与 `next_action_at()`，改调用 `_dispatch_servo_hold(audit, measured_q=state[:6])`。

此专用方法必须执行：

```python
outcome = self.backend.step(self._servo_hold_target, None)
ok, message = outcome
```

它复用普通下发的结果有限性、clamp、reason 和 reject 处理；event 固定 `servo_hold_dispatch`，所有 gripper 字段为 `None`/`False`，不得调用 `set_gripper_closedness`。拒绝仍产生 `StopRun("backend_rejected: ...")`。

普通 `inference_result` 写入处记录 optional 来源字段。仅对整型时间戳计算 `cam1_age_ns`、`cam2_age_ns`、`camera_skew_ns`；仅有限 `(7,)` state 写 list；seed 为 `None` 的 `noise_mode` 为 `fresh_per_inference`，否则是 `fixed_per_worker`。审计不得影响调度或安全决策。

- [ ] **Step 4: 验证通过**

Run:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_controller.py
```

Expected: 所有 controller assertions 通过；dry-run、stale-result、夹爪确认和 watchdog 测试继续绿色。

- [ ] **Step 5: 提交**

```bash
git add smolvla_edge_deploy/edge/controller.py smolvla_edge_deploy/edge/test_controller.py
git commit -m "feat: add servo hold oscillation diagnostic"
```

### Task 3: CLI 接线、运行手册和回归验证

**Files:**
- Modify: `smolvla_edge_deploy/edge/autonomy.py:96-271`
- Modify: `smolvla_edge_deploy/edge/test_autonomy_cli.py:1-101`
- Modify: `docs/SMOLVLA_AUTONOMY_RUNBOOK.md:1-260`

**Interfaces:**
- Consumes: `start_inference_worker(..., fixed_diffusion_noise_seed=...)` 和 `AutonomyController(..., diagnostic_servo_hold=...)`。
- Produces: CLI `--fixed-diffusion-noise-seed INT`、`--diagnostic-servo-hold`；diagnostic hold 下 `use_gripper=False`。

- [ ] **Step 1: 写失败测试**

在 `test_autonomy_cli.py` 增加：

```python
def test_cli_forwards_fixed_noise_and_servo_hold_without_enabling_gripper(tmp_path):
    observed, session = {}, FakeSession()
    original = autonomy.build_controller
    autonomy.build_controller = lambda **kwargs: (observed.update(kwargs) or session)
    try:
        assert autonomy.main([
            "--models", "models", "--log-dir", str(tmp_path), "--execute",
            "--confirm-fixed-task", "--fixed-diffusion-noise-seed", "17",
            "--diagnostic-servo-hold",
        ]) == 0
    finally:
        autonomy.build_controller = original
    assert observed["fixed_diffusion_noise_seed"] == 17
    assert observed["diagnostic_servo_hold"] is True
    assert observed["use_gripper"] is False
```

保留 `test_execute_requires_fixed_task_confirmation`，证明新开关未降低 execute 门槛。

- [ ] **Step 2: 确认失败**

Run:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_autonomy_cli.py
```

Expected: FAIL，`argparse` 不认识新参数或 builder 未收到新参数。

- [ ] **Step 3: 最小实现与手册**

在 parser 添加：

```python
parser.add_argument("--fixed-diffusion-noise-seed", type=int, default=None)
parser.add_argument("--diagnostic-servo-hold", action="store_true")
```

扩展 `build_controller`，把前者传给 worker，后者传给 controller。创建 `RealBackend` 时只有 `mode is RunMode.EXECUTING and not diagnostic_servo_hold` 才传 `use_gripper=True`。不要修改已有 `--execute` 确认检查。

在 runbook 加“闭环往复诊断”：随机基线、`--fixed-diffusion-noise-seed 0`、`--diagnostic-servo-hold` 三个短时单变量真机命令，明确同初始姿态、急停/`Ctrl+C`、无自动执行，并说明筛选 `inference_result|dispatch|servo_hold_dispatch` 和结果判读。

- [ ] **Step 4: 全套离线验证**

Run:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_inference_worker.py
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_controller.py
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_autonomy_cli.py
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_scheduler.py
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/test_backends.py
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/run_tests.py
git diff --check
```

Expected: 所有命令退出 0；无 `--models` 的 worker 测试不要求 GPU；既有 safety/backend 契约无回归。

- [ ] **Step 5: 提交**

```bash
git add smolvla_edge_deploy/edge/autonomy.py smolvla_edge_deploy/edge/test_autonomy_cli.py docs/SMOLVLA_AUTONOMY_RUNBOOK.md
git commit -m "feat: expose oscillation diagnostic modes"
```

## Plan Self-Review

- Spec coverage: Task 1 覆盖固定 noise 与输入来源；Task 2 覆盖真实 `step()` 无夹爪 servo hold 与审计；Task 3 覆盖 CLI、门槛、runbook 与回归。
- Placeholder scan: 没有 `TODO`、`TBD`、未命名接口或泛化测试步骤；每项都有失败测试、命令、实现边界、验证和提交。
- Type consistency: `fixed_diffusion_noise_seed` 在 worker、result、controller、CLI 使用同一名称；`diagnostic_servo_hold` 只在 controller/CLI；`servo_hold_dispatch` 是唯一诊断下发事件名。
