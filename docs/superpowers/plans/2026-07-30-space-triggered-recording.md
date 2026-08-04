# Space 接入触发录制 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 仅在第一次遥操接入成功时创建和写入原始数据 session；等待对齐、接入被拒绝或从未接入的退出不产生 session。

**Architecture:** `GelloTeleop` 将录制拆为准备和启动两个阶段。`prepare_recording()` 提前启动两路相机与可选预览，但只保存录制配置；主循环在对齐检查通过后、调用 `backend.engage()` 前调用无参数 `start_recording()` 创建 `SessionRecorder` 和状态采样器。录制初始化异常使该次接入失败，机械臂保持 WAITING。

**Tech Stack:** Python 3.12、现有 `SessionRecorder`、RealSense/UVC 后台线程、离线 `teleop/real/test_engagement.py`。

## Global Constraints

- `--record-dir` 仍只支持 `--target real|mirror`，且两路相机必须成功打开。
- 启动等待阶段只能预览，不能创建 `SessionRecorder`、`session_*` 或写入相机/状态。
- `Space`/`Enter` 只有在既有 10° 对齐门槛通过后才触发录制；拒绝接入不产生 session。
- recorder 必须在 `backend.engage()` 前成功启动；启动失败时不调用 `backend.engage()`。
- `Esc`/`x` 不结束 session；`Ctrl+C`/正常退出沿用 `stop_recording()` 写入 `summary.json`。
- 不修改任务目录、任务名称或每任务 50 条上限。

---

### Task 1: 拆分录制准备与延迟启动

**Files:**

- Modify: `teleop/gello_teleop.py:214-289, 642-659, 915-930`
- Test: `teleop/real/test_engagement.py`

**Interfaces:**

- Produces `prepare_recording(output_root, external_camera=None, preview=False) -> None`：启动相机流、保存待创建的录制配置，不创建 `SessionRecorder`。
- Changes `start_recording()` to无参数方法：读取已准备配置，创建 recorder、写相机元数据、启动 `HardwareStateSampler`；未准备时抛出 `RuntimeError`。
- `self._recording_prepared: bool` 表示等待首次成功接入；`self.recorder is None` 仍表示尚未保存数据。

- [ ] **Step 1: 写“准备阶段不创建 session”的失败测试**

在 `test_engagement.py` 新增最小 stub，绕过真实相机：

```python
def test_prepare_recording_only_starts_camera_streams():
    t = make([0] * 6)
    calls = []
    t._start_camera_streams = lambda path, preview: calls.append((path, preview))
    t.prepare_recording("data", "/dev/video-test", preview=True)
    assert calls == [("/dev/video-test", True)]
    assert t.recorder is None
    assert t._recording_prepared is True
```

确保 `make()` 为 stub 补齐 `recorder=None`、`camera_stream=None`、
`external_camera_stream=None`、`camera_preview=None` 和 `state_sampler=None`。

- [ ] **Step 2: 运行测试并确认失败**

Run: `python teleop/real/test_engagement.py`

Expected: 因 `prepare_recording` 不存在而失败；现有接入测试仍先运行。

- [ ] **Step 3: 实现准备阶段与无参数启动阶段**

将现有 `start_recording(output_root, external_camera, preview)` 拆分：

```python
def prepare_recording(self, output_root, external_camera=None, preview=False):
    if not self.backend.is_real:
        raise ValueError("--record-dir requires --target real or mirror")
    self._start_camera_streams(external_camera, preview=preview)
    self._recording_output_root = output_root
    self._recording_prepared = True

def start_recording(self):
    if not self._recording_prepared:
        raise RuntimeError("recording was not prepared")
    # 创建 SessionRecorder、写 camera_calibration.json/external_camera.json，启动采样器
```

保留现有失败清理逻辑：启动 recorder 任何一步异常时调用 `stop_recording()`、设
`_recording_prepared=False` 后重新抛出；仅在整个流程成功后也设
`_recording_prepared=False`，防止二次接入创建第二个 session。

- [ ] **Step 4: 运行准备阶段测试并确认通过**

Run: `python teleop/real/test_engagement.py`

Expected: 新增测试与原有五项接入行为均通过。

- [ ] **Step 5: 写“成功接入才启动 recorder”的失败测试**

扩展 `StubReal` 以接收 `events` 列表，`engage()` 追加 `"engage"`。新增：

```python
def test_aligned_manual_engage_starts_recording_before_arm_motion():
    t = make([3, 0, 0, 0, 0, 0])
    events = []
    t.backend.events = events
    t._recording_prepared = True
    t.start_recording = lambda: events.append("record")
    threshold, ramp, auto = t.engage_params()
    t._loop(flags(engage=True), threshold, ramp, auto)
    assert events[:2] == ["record", "engage"]
```

再加入启动失败行为：

```python
def test_recording_failure_refuses_aligned_engagement():
    t = make([3, 0, 0, 0, 0, 0])
    t._recording_prepared = True
    t.start_recording = lambda: (_ for _ in ()).throw(RuntimeError("camera failed"))
    threshold, ramp, auto = t.engage_params()
    t._loop(flags(engage=True), threshold, ramp, auto)
    assert t.backend.engaged == 0
    assert len(t.backend.sent) == 0
```

- [ ] **Step 6: 运行接入测试并确认新增断言失败**

Run: `python teleop/real/test_engagement.py`

Expected: 两个新断言失败，因为主循环还未调用 recorder 启动或处理其异常。

- [ ] **Step 7: 在获准接入点延迟启动 recorder**

在主循环的 `if auto or (manual and aligned):` 分支中、`backend.engage(...)` 之前加入：

```python
if self._recording_prepared:
    try:
        self.start_recording()
    except Exception as exc:
        flags["engage"] = False
        print(f"\n[Record] Cannot start data capture; engagement refused: {exc}")
    else:
        engaged = True
        engage_start = time.time()
        ramp_start_ctrl = np.asarray(reference, dtype=np.float64).copy()
        self.prev_angles = ramp_start_ctrl.copy()
        self.backend.engage(ramp_start_ctrl)
```

将原有设置 `engaged=True`、斜坡参考与 `backend.engage()` 的语句移动到该 `else`；
保证 recorder 启动失败后不设置 `engaged=True`、不进入斜坡、也不下发 `servoJ`，且
本轮仍正常走 WAITING 的 `hold()`、视图同步和周期 sleep。

- [ ] **Step 8: 运行接入测试并确认通过**

Run: `python teleop/real/test_engagement.py`

Expected: 七项接入行为全部通过，成功接入中的事件顺序为 `record` 后 `engage`。

- [ ] **Step 9: 修改命令行调用点**

在 `main()` 的 `if args.record_dir:` 分支将：

```python
teleop.start_recording(args.record_dir, args.external_camera,
                       preview=args.camera_preview)
```

替换为：

```python
teleop.prepare_recording(args.record_dir, args.external_camera,
                         preview=args.camera_preview)
```

错误文案改为“Cannot prepare complete data capture”，保留失败时关闭 backend/GELLO 的逻辑。

- [ ] **Step 10: 提交延迟录制实现与测试**

```bash
git add teleop/gello_teleop.py teleop/real/test_engagement.py
git commit -m "feat: start recording on teleop engagement"
```

### Task 2: 更新采集语义说明并验证门禁

**Files:**

- Modify: `docs/QUICKSTART_REAL_DATA_COLLECTION.md`
- Modify: `data_collection/README.md`

**Interfaces:**

- Consumes: `--record-dir` 的延迟录制语义。
- Produces: 用户可复制的“启动 → 对齐 → Space/Enter → Ctrl+C”流程，不再声称启动即开始保存。

- [ ] **Step 1: 更新快速采集说明**

在 `QUICKSTART_REAL_DATA_COLLECTION.md` 的“接入、操作与退出”段落加入：

```text
带 --record-dir 时，程序启动阶段只启动相机；Space 接入成功的那一刻才创建
data/session_* 并开始保存。对齐失败或未接入退出不会产生 session。Ctrl+C 结束并保存本条示范；Esc 仅脱离遥操，不停止本条录制。
```

- [ ] **Step 2: 更新数据格式说明**

将 `data_collection/README.md` 的“每次运行创建”改为“每次成功接入后创建”，并加入：

```text
一次成功接入到 Ctrl+C 对应一条 raw session；不要在同一进程内以 Esc/Space 拼接多条示范。
```

- [ ] **Step 3: 运行完整离线门禁与格式检查**

Run: `python teleop/real/run_tests.py && python -m py_compile teleop/gello_teleop.py && git diff --check`

Expected: recorder、安全过滤器、DH、复位、后端、接入、仿真回归所有 suites PASS；不连接硬件。

- [ ] **Step 4: 提交说明改动**

```bash
git add docs/QUICKSTART_REAL_DATA_COLLECTION.md data_collection/README.md
git commit -m "docs: clarify engagement-triggered recording"
```
