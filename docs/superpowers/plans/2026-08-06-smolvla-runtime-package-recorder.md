# SmolVLA 真机运行包录制 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为每次可选的 SmolVLA 自主运行生成外置磁盘诊断包，精确关联模型输入 RGB、完整预测块和 50 Hz 实际控制/RTDE 状态，同时不阻塞控制循环。

**Architecture:** 父进程在任何设备生命周期前创建 `RuntimePackageRecorder`，它以有界后台队列写时间线并在停止后落盘数值 `.npz`。CUDA worker 从共享内存取得实际推理输入后，把该 RGB 对以 `request_id` 投给自己的有界 JPEG 写线程；结果只把 ID、动作和小型来源数据返回父进程。控制器把每个 inference、dispatch、hold 和 servo-hold 事件同时投递审计日志和运行包记录器，任何运行中写入拥塞只计数、绝不阻塞或改变控制语义。

**Tech Stack:** Python 3.12、NumPy、OpenCV（已是外置 RGB 相机硬件依赖）、`threading`/`queue`、`multiprocessing.shared_memory`、JSONL、现有无 pytest 的离线测试脚本。

## Global Constraints

- 新 CLI 默认关闭；未给 `--record-runtime-package` 时不得创建目录、启动写线程、复制 RGB 或改变既有默认推理行为。
- 默认根目录必须为 `/media/kaly-guo/gello_data/smolvla_diagnostics`，每次运行必须使用唯一 `run_<time_ns>` 子目录。
- RGB 仅记录 worker 实际消费的观测，RGB JPEG quality 固定为 80；不得按 30 Hz 相机回调录制，也不得在 50 Hz 父控制线程编码或写 JPEG。
- 所有队列必须是有界且 `put_nowait`；图像/数值记录满、编码失败或写盘失败只能计数与降级记录，不能阻塞 `backend.step()`、不能改变 `SafetyFilter`、不能绕过 `RealBackend.step()`。
- 运行包目录创建失败必须早于任意 worker、相机或 RTDE 生命周期；worker 图像初始化失败必须由 worker ready 门控在 `backend.connect()`/`engage()` 前阻止真机执行。
- `request_id` 必须随同共享 mailbox 的一致 snapshot 传回 `InferenceResult`；图像文件名、推理数值记录和控制时间线用同一 ID 对齐。
- 不提交 ONNX 权重、`autonomy_runs/`、`/media` 的实机数据或 `TEMP_HANDOFF_AUTONOMY_JITTER.md`。

---

## File Structure

- Create: `smolvla_edge_deploy/edge/runtime_package.py` — 包目录准备、父进程有界数值/JSONL writer、worker 有界 JPEG writer。
- Create: `smolvla_edge_deploy/edge/test_runtime_package.py` — 不依赖相机、RTDE 或 CUDA 的包格式、背压和 JPEG writer 合约。
- Modify: `smolvla_edge_deploy/edge/autonomy_types.py` — 给 request/result 增加稳定 `request_id` 与图像投递状态。
- Modify: `smolvla_edge_deploy/edge/inference_worker.py` — mailbox 存取 ID，worker 以实际 snapshot 向 JPEG writer 非阻塞投递并返回结果来源。
- Modify: `smolvla_edge_deploy/edge/test_inference_worker.py` — mailbox、结果和 worker 图片投递的 request-ID 合约。
- Modify: `smolvla_edge_deploy/edge/controller.py` — 将所有有效推理块和控制事件镜像到运行包；保证 worker 先 drain 再关闭父 writer。
- Modify: `smolvla_edge_deploy/edge/test_controller.py` — 验证 inference/control 数值记录以及普通 dispatch、hold、servo-hold 语义。
- Modify: `smolvla_edge_deploy/edge/autonomy.py` — 增加 CLI、在设备对象前创建录制器、传入 worker/controller 并向操作者打印包路径。
- Modify: `smolvla_edge_deploy/edge/test_autonomy_cli.py` — 验证默认关闭、参数透传、启动前目录失败。
- Modify: `docs/SMOLVLA_AUTONOMY_RUNBOOK.md` — 增加真机前置检查、启动命令、包内容和停止后检查命令。

### Task 1: 请求 ID 数据契约与共享 mailbox

**Files:**
- Modify: `smolvla_edge_deploy/edge/autonomy_types.py:34-58`
- Modify: `smolvla_edge_deploy/edge/inference_worker.py:35-184,241-292,360-397`
- Modify: `smolvla_edge_deploy/edge/test_inference_worker.py:29-85,199-297`

**Interfaces:**
- Consumes: `InferenceRequest(observation: Observation, requested_ns: int)` 与 `InferenceResult` 的现有来源字段。
- Produces: `InferenceRequest(..., request_id: int = 0)`；`InferenceResult(..., request_id: int = 0, image_enqueued: bool = False)`；`SharedObservationMailbox.publish()`/`snapshot_after()` 保留同一个整数 ID。

- [ ] **Step 1: 写会失败的 mailbox/request-ID 测试**

  在 `test_inference_worker.py` 添加：

  ```python
  def test_shared_observation_mailbox_preserves_request_id_in_snapshot():
      context = worker_module.mp.get_context("spawn")
      mailbox = SharedObservationMailbox.create(context)
      try:
          rgb = np.zeros((480, 640, 3), dtype=np.uint8)
          request = InferenceRequest(
              observation=Observation(
                  CameraFrame(rgb, 101), CameraFrame(rgb, 102),
                  np.arange(7, dtype=np.float32), observed_ns=103,
              ),
              requested_ns=104,
              request_id=77,
          )
          assert mailbox.publish(request) is True
          _sequence, restored = mailbox.snapshot_after(0)
          assert restored.request_id == 77
      finally:
          mailbox.close()
  ```

  并在 `test_inference_result_preserves_request_input_provenance()` 中传入 `request_id=77,
  image_enqueued=True`，断言两个字段原样保留。

  在文件底部的 `if __name__ == "__main__":` 顺序中加入
  `test_shared_observation_mailbox_preserves_request_id_in_snapshot()`，使直接运行脚本会执行新测试。

- [ ] **Step 2: 运行测试，确认它因缺少字段而失败**

  Run: `python smolvla_edge_deploy/edge/test_inference_worker.py`

  Expected: FAIL，报 `InferenceRequest.__init__()` 不接受 `request_id` 或 snapshot 没有该属性。

- [ ] **Step 3: 实现最小 request-ID 传递**

  在 `autonomy_types.py` 的两个 frozen dataclass 增加默认字段，保证既有测试构造仍可用：

  ```python
  @dataclass(frozen=True)
  class InferenceRequest:
      observation: Observation
      requested_ns: int
      request_id: int = 0

  @dataclass(frozen=True)
  class InferenceResult:
      # 保留全部已有字段
      fixed_diffusion_noise_seed: int | None = None
      request_id: int = 0
      image_enqueued: bool = False
  ```

  在 `SharedObservationDescriptor` 中增加 `request_id: object`，`create()` 以
  `context.Value("q", 0)` 初始化；`publish()` 在持锁 copy 后写入
  `int(request.request_id)`；`snapshot_after()` 读出该值并构造
  `InferenceRequest(..., request_id=request_id)`。在 `_worker_main` 创建结果时使用
  `request_id=request.request_id`，此时 `image_enqueued` 暂保持 `False`。

- [ ] **Step 4: 运行 worker 离线套件，确认原契约未回归**

  Run: `python smolvla_edge_deploy/edge/test_inference_worker.py`

  Expected: PASS inference worker lifecycle。

- [ ] **Step 5: 提交 request-ID 契约**

  ```bash
  git add smolvla_edge_deploy/edge/autonomy_types.py \
    smolvla_edge_deploy/edge/inference_worker.py \
    smolvla_edge_deploy/edge/test_inference_worker.py
  git commit -m "feat: associate inference snapshots with request ids"
  ```

### Task 2: 实现独立、有界的运行包 writer

**Files:**
- Create: `smolvla_edge_deploy/edge/runtime_package.py`
- Create: `smolvla_edge_deploy/edge/test_runtime_package.py`

**Interfaces:**
- Consumes: `InferenceResult`、控制器产生的 JSON-serializable event dict、包根目录 `Path`。
- Produces: `RuntimePackageRecorder(root, manifest, max_events=4096)`，包含 `start() -> Path`、`record_inference(result, *, dispatch_ns, image_enqueued)`、`record_event(event)`、`close(reason)`；`InferenceImageRecorder(package_path, max_pairs=8, jpeg_quality=80)`，包含 `start()`、`offer(request_id, cam1_rgb, cam2_rgb) -> bool`、`close()`。

- [ ] **Step 1: 写会失败的包格式与目录失败测试**

  创建 `test_runtime_package.py`；文件头必须包含下列实际 imports，文件底部以
  `tempfile.TemporaryDirectory()` 创建 `Path` 后依次调用本任务的全部测试并打印
  `PASS runtime package`：

  ```python
  import json
  from pathlib import Path
  import sys
  import tempfile
  import time

  import numpy as np

  _PROJECT_ROOT = Path(__file__).resolve().parents[2]
  if str(_PROJECT_ROOT) not in sys.path:
      sys.path.insert(0, str(_PROJECT_ROOT))

  from smolvla_edge_deploy.edge.autonomy_types import InferenceResult
  from smolvla_edge_deploy.edge.runtime_package import (
      InferenceImageRecorder, RuntimePackageRecorder,
  )
  ```

  添加：

  ```python
  def test_runtime_package_writes_inference_control_and_manifest(tmp_path):
      recorder = RuntimePackageRecorder(
          tmp_path, manifest={"schema_version": 1, "mode": "dry_run"}
      )
      package = recorder.start()
      result = InferenceResult(
          chunk=np.arange(350, dtype=np.float32).reshape(50, 7),
          observed_ns=10, started_ns=11, finished_ns=12,
          requested_ns=9, cam1_captured_ns=7, cam2_captured_ns=8,
          input_state=np.arange(7, dtype=np.float32), request_id=42,
          image_enqueued=True,
      )
      recorder.record_inference(result, dispatch_ns=13, image_enqueued=True)
      recorder.record_event({
          "event": "dispatch", "monotonic_ns": 14, "mode": "dry_run",
          "raw_action": [0.0] * 7, "joint_target": [0.0] * 6,
          "blended_joint_target": [0.0] * 6,
          "filtered_joint_target": [0.0] * 6,
          "measured_q": [0.0] * 6, "measured_dq": [0.0] * 6,
          "backend_ok": True,
      })
      recorder.close("tick_limit")
      inference = np.load(package / "inference.npz")
      control = np.load(package / "control.npz")
      assert inference["request_id"].tolist() == [42]
      assert inference["raw_action_chunk"].shape == (1, 50, 7)
      assert control["event_type"].tolist() == ["dispatch"]
      assert json.loads((package / "manifest.json").read_text())["schema_version"] == 1
      assert json.loads((package / "summary.json").read_text())["reason"] == "tick_limit"

  def test_runtime_package_rejects_a_file_as_root_before_any_writer_thread(tmp_path):
      root_file = tmp_path / "not-a-directory"
      root_file.write_text("x")
      recorder = RuntimePackageRecorder(root_file, manifest={"schema_version": 1})
      try:
          recorder.start()
      except FileExistsError:
          pass
      else:
          raise AssertionError("file root must reject package startup")
      assert recorder.thread_started is False

  def test_image_recorder_writes_two_jpegs_named_by_request_id(tmp_path):
      (tmp_path / "frames" / "cam1").mkdir(parents=True)
      (tmp_path / "frames" / "cam2").mkdir(parents=True)
      images = InferenceImageRecorder(tmp_path, max_pairs=2)
      images.start()
      assert images.offer(31, np.full((4, 4, 3), 20, np.uint8),
                          np.full((4, 4, 3), 40, np.uint8)) is True
      images.close()
      for camera in ("cam1", "cam2"):
          assert (tmp_path / "frames" / camera / "31.jpg").read_bytes()[:2] == b"\xff\xd8"
  ```

- [ ] **Step 2: 运行测试，确认模块尚不存在**

  Run: `python smolvla_edge_deploy/edge/test_runtime_package.py`

  Expected: FAIL，报 `ModuleNotFoundError: smolvla_edge_deploy.edge.runtime_package`。

- [ ] **Step 3: 实现 parent 数值 writer 和图像 writer 的最小安全接口**

  在 `runtime_package.py` 定义固定 schema 常量与两个类。`RuntimePackageRecorder.start()` 必须按如下
  顺序执行：

  ```python
  self.root.mkdir(parents=True, exist_ok=True)
  self.path = self.root / f"run_{time.time_ns()}"
  self.path.mkdir(exist_ok=False)
  (self.path / "frames" / "cam1").mkdir(parents=True)
  (self.path / "frames" / "cam2").mkdir(parents=True)
  (self.path / "manifest.json").write_text(json.dumps(self.manifest, indent=2) + "\n")
  self._thread = threading.Thread(target=self._run, daemon=True,
                                  name="smolvla-runtime-package")
  self._thread.start()
  ```

  `record_inference()` 在调用线程内只执行 `np.asarray(..., dtype=np.float32).copy()` 和
  `self._queue.put_nowait(("inference", payload))`；queue 满时增加 `dropped_events` 并立即返回。
  `record_event()` 同样只复制 dict、非阻塞投递。后台 `_run()` 仅处理三类消息：把所有 event 写入
  `events.jsonl`，把 `event in {"dispatch", "servo_hold_dispatch", "hold"}` 标准化为统一六/七维
  float32 数组并积累为 control 行，以及积累 inference 行。`close(reason)` 在控制停止后 drain 队列，
  用文件句柄写 `np.savez_compressed()` 临时文件并 `Path.replace()` 为 `inference.npz`、`control.npz`，
  最后写 `summary.json`；缺省数字使用 `np.nan`、缺省整数使用 `-1`，同时保存明确的 `*_valid` bool。

  inference 行的固定字段为 `request_id`、`observed_ns`、`requested_ns`、`cam1_captured_ns`、
  `cam2_captured_ns`、`started_ns`、`finished_ns`、`dispatch_ns`、`input_state[7]`、
  `raw_action_chunk[50,7]`、`fixed_diffusion_noise_seed`、`fixed_diffusion_noise_seed_valid` 和
  `image_enqueued`。control 行的固定字段为 `event_type`、`monotonic_ns`、`action_time_ns`、
  `block_id`、`outgoing_block_id`、`blend_weight`、`raw_action[7]`、`joint_target[6]`、
  `outgoing_joint_target[6]`、`incoming_joint_target[6]`、`blended_joint_target[6]`、
  `filtered_joint_target[6]`、`measured_q[6]`、`measured_dq[6]`、`gripper_ctrl`、`backend_ok` 和
  `would_send`。`filter_reason`、`filter_clamped`、hold/reject 细节和所有未标准化字段只保留在 JSONL。

  父 writer 的 `_run()` 必须以 `try/except (OSError, TypeError, ValueError)` 包住单条 JSONL/数组处理；
  失败时递增 `write_errors`、保留已积累的先前记录并继续 drain。`close()` 也必须把 NPZ/summary 写入
  错误转为 `close_error` 字符串和 summary 计数，而不是向控制器传播异常。

  `InferenceImageRecorder.start()` 必须 lazy-import `cv2`，确认包的两个 frame 目录存在并启动 daemon
  thread。`offer()` 不复制 worker 的 snapshot RGB，也不等待：

  ```python
  try:
      self._queue.put_nowait((int(request_id), cam1_rgb, cam2_rgb))
      self.enqueued_pairs += 1
      return True
  except queue.Full:
      self.dropped_pairs += 1
      return False
  ```

  图像线程使用 `cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)` 与
  `cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])`；每张成功编码的 bytes 先写同目录
  `.<request_id>.jpg.tmp`，再原子 `replace()` 为 `<request_id>.jpg`。编码/写入异常只增加失败计数。
  `close()` drain 后由图像线程写 `image_summary.json`，至少包含
  `enqueued_pairs`、`dropped_pairs`、`written_pairs`、`failed_pairs`、`jpeg_quality`。

- [ ] **Step 4: 增加背压和 JPEG 错误的确定性测试，并运行整个包套件**

  在同一测试文件添加两个无需相机的测试：

  ```python
  def test_image_recorder_drops_full_queue_without_waiting(tmp_path):
      images = InferenceImageRecorder(tmp_path, max_pairs=1)
      images._queue.put_nowait((1, np.zeros((1, 1, 3), np.uint8),
                                np.zeros((1, 1, 3), np.uint8)))
      started = time.monotonic()
      assert images.offer(2, np.zeros((1, 1, 3), np.uint8),
                          np.zeros((1, 1, 3), np.uint8)) is False
      assert time.monotonic() - started < 0.1
      assert images.dropped_pairs == 1

  def test_image_recorder_records_encoder_failure_in_summary(tmp_path):
      (tmp_path / "frames" / "cam1").mkdir(parents=True)
      (tmp_path / "frames" / "cam2").mkdir(parents=True)
      images = InferenceImageRecorder(tmp_path, max_pairs=2)
      images.start()
      original_write_pair = images._write_pair
      def fail_write_pair(*_args):
          raise OSError("disk")
      images._write_pair = fail_write_pair
      try:
          assert images.offer(9, np.zeros((2, 2, 3), np.uint8),
                              np.zeros((2, 2, 3), np.uint8)) is True
      finally:
          images.close()
          images._write_pair = original_write_pair
      assert json.loads((tmp_path / "image_summary.json").read_text())["failed_pairs"] == 1
  ```

  Run: `python smolvla_edge_deploy/edge/test_runtime_package.py`

  Expected: PASS runtime package.

- [ ] **Step 5: 提交 runtime package 基础设施**

  ```bash
  git add smolvla_edge_deploy/edge/runtime_package.py \
    smolvla_edge_deploy/edge/test_runtime_package.py
  git commit -m "feat: add asynchronous runtime package writer"
  ```

### Task 3: worker 以实际推理输入异步保存 JPEG

**Files:**
- Modify: `smolvla_edge_deploy/edge/inference_worker.py:241-397`
- Modify: `smolvla_edge_deploy/edge/test_inference_worker.py:75-85,298-343`

**Interfaces:**
- Consumes: `InferenceImageRecorder`、从 `SharedObservationMailbox.snapshot_after()` 取得的唯一 RGB
  arrays、带 request ID 的 `InferenceRequest`。
- Produces: `start_inference_worker(models_dir, fixed_diffusion_noise_seed=None, runtime_package_path=None)`；
  `InferenceResult.image_enqueued` 代表 worker 是否已非阻塞接受该 RGB 对。

- [ ] **Step 1: 写会失败的 worker 图片投递测试**

  在 `test_inference_worker.py` 添加直接调用 worker 内部 helper 的测试；先将 helper 设计为
  `_record_inference_images(image_recorder, request) -> bool`：

  ```python
  def test_worker_records_the_snapshot_images_with_its_request_id():
      class Images:
          def __init__(self):
              self.calls = []
          def offer(self, request_id, cam1, cam2):
              self.calls.append((request_id, cam1.copy(), cam2.copy()))
              return True

      images = Images()
      request = InferenceRequest(
          Observation(CameraFrame(np.full((2, 2, 3), 1, np.uint8), 1),
                      CameraFrame(np.full((2, 2, 3), 2, np.uint8), 2),
                      np.zeros(7, np.float32), 3),
          requested_ns=4, request_id=55,
      )
      assert worker_module._record_inference_images(images, request) is True
      assert images.calls[0][0] == 55
      assert images.calls[0][1][0, 0, 0] == 1
      assert images.calls[0][2][0, 0, 0] == 2
  ```

  在文件底部的直接运行顺序中加入
  `test_worker_records_the_snapshot_images_with_its_request_id()`。

- [ ] **Step 2: 运行测试，确认 helper 不存在**

  Run: `python smolvla_edge_deploy/edge/test_inference_worker.py`

  Expected: FAIL，报 `AttributeError`，缺少 `_record_inference_images`。

- [ ] **Step 3: 将 worker 图片 writer 接入生命周期**

  修改 `_worker_main` 签名末尾增加 `runtime_package_path`。在加载 runtime 前按如下分支创建并启动
  `InferenceImageRecorder`，使 OpenCV/目录错误进入已有外层 `except` 并上报 worker startup error：

  ```python
  image_recorder = None
  if runtime_package_path is not None:
      from .runtime_package import InferenceImageRecorder
      image_recorder = InferenceImageRecorder(Path(runtime_package_path))
      image_recorder.start()
  ```

  在 `compute_action_chunk()` 成功后、构造 `InferenceResult` 前调用：

  ```python
  image_enqueued = _record_inference_images(image_recorder, request)
  ```

  helper 在 recorder 为 `None` 时返回 `False`，否则只调用 `offer(request.request_id,
  request.observation.cam1.rgb, request.observation.cam2.rgb)`。`InferenceResult` 写入这个 bool 与
  request ID。`finally` 中先调用 `image_recorder.close()`（若存在），再关闭 mailbox。将
  `runtime_package_path` 作为可选参数从 `start_inference_worker()` 传给 spawned process，默认 None
  时保持现有 worker 行为。

- [ ] **Step 4: 运行 worker 契约与可选 CUDA 集成测试**

  Run: `python smolvla_edge_deploy/edge/test_inference_worker.py`

  Expected: PASS inference worker lifecycle。

  如本机 ONNX 可用，再运行：

  ```bash
  python smolvla_edge_deploy/edge/test_inference_worker.py --models "$SMOLVLA_MODELS"
  ```

  Expected: worker result 带 `[50, 7]`，默认 `image_enqueued is False`，且不需要创建运行包。

- [ ] **Step 5: 提交 worker JPEG 接入**

  ```bash
  git add smolvla_edge_deploy/edge/inference_worker.py \
    smolvla_edge_deploy/edge/test_inference_worker.py
  git commit -m "feat: record worker inference image pairs asynchronously"
  ```

### Task 4: 控制器保存完整预测和每个控制路径的数值时序

**Files:**
- Modify: `smolvla_edge_deploy/edge/controller.py:29-177,255-467`
- Modify: `smolvla_edge_deploy/edge/test_controller.py:180-350,791-1002`

**Interfaces:**
- Consumes: 可选的已启动 `RuntimePackageRecorder`；带 `request_id`/`image_enqueued` 的
  `InferenceResult`；现有 audit event payload。
- Produces: `AutonomyController(..., runtime_package=None)`；每个收到的 result 一条 inference 数值行，
  每次 `dispatch`、`servo_hold_dispatch`、`hold` 一条 control 数值行；worker close 先于 package close。

- [ ] **Step 1: 写会失败的 controller 运行包集成测试**

  在 `test_controller.py` 导入 `RuntimePackageRecorder`，添加：

  ```python
  def test_controller_mirrors_prediction_and_dispatch_to_runtime_package(tmp_path):
      package = RuntimePackageRecorder(tmp_path / "packages", manifest={"schema_version": 1})
      package.start()
      result = InferenceResult(
          chunk=np.ones((50, 7), np.float32), observed_ns=0,
          started_ns=1, finished_ns=1, requested_ns=0,
          cam1_captured_ns=0, cam2_captured_ns=0,
          input_state=np.arange(7, dtype=np.float32), request_id=9,
          image_enqueued=True,
      )
      controller = AutonomyController(
          backend=FakeBackend(), frames=ReadyFrames(), worker=FakeWorker(result),
          state_reader=lambda: np.zeros(7, np.float32), mode=RunMode.DRY_RUN,
          audit_root=tmp_path / "audit", runtime_package=package,
          monotonic_ns=FakeClock(), sleep=lambda _seconds: None,
      )
      assert controller.run(max_ticks=1) == "tick_limit"
      inference = np.load(package.path / "inference.npz")
      control = np.load(package.path / "control.npz")
      assert inference["request_id"].tolist() == [9]
      assert np.array_equal(inference["raw_action_chunk"][0], result.chunk)
      assert control["event_type"].tolist() == ["dispatch"]
  ```

  再为 `diagnostic_servo_hold=True` 加一个三 tick 测试，断言 `control["event_type"]` 为三个
  `"servo_hold_dispatch"`，模型 chunk 仍只有一条 inference 记录，且 control 的 gripper 有效位为 false。
  在 `test_controller.py` 底部的直接运行顺序中调用这两个新测试并传入独立的临时子目录。

- [ ] **Step 2: 运行测试，确认构造函数尚不接受 package**

  Run: `python smolvla_edge_deploy/edge/test_controller.py`

  Expected: FAIL，报 `AutonomyController.__init__()` 不接受 `runtime_package`。

- [ ] **Step 3: 以不改变控制决定的方式接入 recorder**

  在构造函数保存 `self.runtime_package = runtime_package`。将 `_write()` 的事件构造提取为局部
  `record`，先保持 `audit.write(record)`，随后仅当 recorder 非 None 时调用
  `self.runtime_package.record_event(record)`：

  ```python
  record = {"event": event, "monotonic_ns": self.monotonic_ns(),
            "mode": self.mode.value,
            "would_send": self.mode is RunMode.DRY_RUN, **payload}
  audit.write(record)
  if self.runtime_package is not None:
      self.runtime_package.record_event(record)
  ```

  对每个从 worker 收到的 `result` 都在 latency 判断之前调用 `record_inference()`，这样导致
  `inference_timeout` 的陈旧预测也仍可分析。对于通过现有 latency 检查的 `result`，都调用
  `_write_inference_result()`，即使 `scheduler.publish()` 返回 `None`；该方法的 payload 增加
  `request_id` 与 `image_enqueued`，并在写 audit 后调用：

  ```python
  if self.runtime_package is not None:
      self.runtime_package.record_inference(
          result, dispatch_ns=dispatch_ns,
          image_enqueued=bool(getattr(result, "image_enqueued", False)),
      )
  ```

  保持 scheduler、`backend.step()`、hold 与 gripper 更新的原有调用顺序。`finally` 的关闭顺序改为：
  `worker.close()`，写最终 stopped event，`runtime_package.close(reason)`，再关闭 backend/audit；在
  `runtime_package is None` 时保持原关闭行为。任何 recorder 方法自身应吞掉后台 I/O 错误，因此不应让
  控制器异常分支改变为 `controller_error`。

- [ ] **Step 4: 运行 controller 与 scheduler 回归套件**

  Run: `python smolvla_edge_deploy/edge/test_controller.py`

  Expected: PASS controller state machine。

  Run: `python smolvla_edge_deploy/edge/test_scheduler.py`

  Expected: PASS action scheduler。

- [ ] **Step 5: 提交控制器数值录制**

  ```bash
  git add smolvla_edge_deploy/edge/controller.py \
    smolvla_edge_deploy/edge/test_controller.py
  git commit -m "feat: capture prediction and control telemetry packages"
  ```

### Task 5: CLI 启动顺序、操作者路径与运行指南

**Files:**
- Modify: `smolvla_edge_deploy/edge/autonomy.py:75-222,252-281`
- Modify: `smolvla_edge_deploy/edge/test_autonomy_cli.py:28-125`
- Modify: `docs/SMOLVLA_AUTONOMY_RUNBOOK.md:181-232`

**Interfaces:**
- Consumes: `RuntimePackageRecorder`、可选 `runtime_package_path` worker 参数、`runtime_package`
  controller 参数。
- Produces: `--record-runtime-package`、`--runtime-package-root PATH`；未启用时 `None` 依赖，启用时
  构建前创建 recorder 并打印唯一 package path。

- [ ] **Step 1: 写会失败的 CLI 参数透传与启动前目录失败测试**

  在 `test_autonomy_cli.py` 添加：

  ```python
  def test_cli_forwards_runtime_package_options(tmp_path):
      observed, session = {}, FakeSession()
      original = autonomy.build_controller
      autonomy.build_controller = lambda **kwargs: (observed.update(kwargs) or session)
      try:
          assert autonomy.main([
              "--models", "models", "--record-runtime-package",
              "--runtime-package-root", str(tmp_path / "packages"),
          ]) == 0
      finally:
          autonomy.build_controller = original
      assert observed["record_runtime_package"] is True
      assert observed["runtime_package_root"] == tmp_path / "packages"

  def test_runtime_package_root_failure_happens_before_worker_start(tmp_path):
      blocked = tmp_path / "blocked"
      blocked.write_text("not a directory")
      original = autonomy.start_inference_worker
      autonomy.start_inference_worker = (
          lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("worker started"))
      )
      try:
          try:
              autonomy.build_controller(
                  models_dir=Path("models"), robot_ip="127.0.0.1", external_camera="/dev/null",
                  mode=RunMode.DRY_RUN, use_gripper=False, log_dir=tmp_path / "audit",
                  stop_requested=lambda: False, record_runtime_package=True,
                  runtime_package_root=blocked,
              )
          except FileExistsError:
              pass
          else:
              raise AssertionError("blocked package root must fail")
      finally:
          autonomy.start_inference_worker = original
  ```

  在 `test_autonomy_cli.py` 底部的 `TemporaryDirectory` 分支中依次调用这两个新测试。

- [ ] **Step 2: 运行 CLI 测试，确认新参数不存在**

  Run: `python smolvla_edge_deploy/edge/test_autonomy_cli.py`

  Expected: FAIL，argparse 不认识 `--record-runtime-package`，或 builder 没有新增关键字参数。

- [ ] **Step 3: 实现启动前准备与可选依赖传递**

  在 `autonomy.py` 定义：

  ```python
  DEFAULT_RUNTIME_PACKAGE_ROOT = Path("/media/kaly-guo/gello_data/smolvla_diagnostics")
  ```

  parser 增加：

  ```python
  parser.add_argument("--record-runtime-package", action="store_true")
  parser.add_argument("--runtime-package-root", type=Path,
                      default=DEFAULT_RUNTIME_PACKAGE_ROOT)
  ```

  `build_controller()` 接受 `record_runtime_package=False, runtime_package_root=...`。在导入/构造
  `RealBackend`、启动 worker 或相机之前，若 flag 为真则创建 `RuntimePackageRecorder` 并执行
  `start()`；manifest 至少含 `schema_version: 1`、`mode`、`diagnostic_servo_hold`、
  `fixed_diffusion_noise_seed`、`models_dir_name`（仅 `models_dir.name`）、`control_dt_ns: 20000000` 与
  `jpeg_quality: 80`。把其 `.path` 传给 `start_inference_worker(..., runtime_package_path=...)`，再把
  recorder 传给 controller。任一后续 build 失败时关闭已创建 worker/backend/streams 后，以
  `runtime_package.close("startup_failed")` 写可诊断的部分包。

  `main()` 将两个参数传入 builder；仅 recorder 存在时打印：

  ```python
  print(f"[Autonomy] runtime package: {session.controller.runtime_package.path}")
  ```

  在 runbook 的“闭环往复诊断”前加一节：给出 `--record-runtime-package` 的真机命令，说明 JPEG 只在
  推理完成时保存、预估约 30–120 MB/min、空间/可写性需在启动前确认，并给出停止后检查：

  ```bash
  export latest=$(ls -dt /media/kaly-guo/gello_data/smolvla_diagnostics/run_* | head -1)
  find "$latest" -maxdepth 2 -type f | sort
  python - <<'PY'
  import json, numpy as np, os
  root = os.environ["latest"]
  print(json.load(open(root + "/summary.json")))
  print(np.load(root + "/inference.npz")["raw_action_chunk"].shape)
  print(np.load(root + "/control.npz")["filtered_joint_target"].shape)
  PY
  ```

- [ ] **Step 4: 运行 CLI、运行包和静态文档检查**

  Run: `python smolvla_edge_deploy/edge/test_autonomy_cli.py`

  Expected: PASS autonomous CLI。

  Run: `python smolvla_edge_deploy/edge/test_runtime_package.py`

  Expected: PASS runtime package。

  Run: `git diff --check`

  Expected: no output and exit 0。

- [ ] **Step 5: 提交 CLI 和 runbook**

  ```bash
  git add smolvla_edge_deploy/edge/autonomy.py \
    smolvla_edge_deploy/edge/test_autonomy_cli.py \
    docs/SMOLVLA_AUTONOMY_RUNBOOK.md
  git commit -m "feat: expose runtime package recording"
  ```

### Task 6: 全套离线验证与真机交接

**Files:**
- Modify: only files changed by Tasks 1–5 if validation exposes a concrete defect; otherwise no source edit.

**Interfaces:**
- Consumes: 完整可选运行包路径、既有安全/worker/controller/CLI 测试命令。
- Produces: 可复现的离线通过证据和只由现场操作者执行的单次真机命令；不自动启动真机。

- [ ] **Step 1: 运行完整离线回归**

  Run:

  ```bash
  python smolvla_edge_deploy/edge/test_runtime_package.py
  python smolvla_edge_deploy/edge/test_inference_worker.py
  python smolvla_edge_deploy/edge/test_controller.py
  python smolvla_edge_deploy/edge/test_autonomy_cli.py
  python smolvla_edge_deploy/edge/test_scheduler.py
  python teleop/real/run_tests.py
  git diff --check
  ```

  Expected: 每个 Python 脚本输出 PASS，`git diff --check` 无输出。

- [ ] **Step 2: 在有本地 ONNX 时运行可选 worker 集成验证**

  Run:

  ```bash
  /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python \
    smolvla_edge_deploy/edge/test_inference_worker.py \
    --models "$SMOLVLA_MODELS"
  ```

  Expected: PASS inference worker lifecycle；不连接 RTDE、不写 `/media` 包。

- [ ] **Step 3: 将真机命令交给现场操作者，不自动执行**

  ```bash
  conda activate smolvla_ur5e
  cd /home/kaly-guo/CodeSpcae/gello_teleop/.worktrees/floor-veto-gripper
  export SMOLVLA_MODELS=/home/kaly-guo/CodeSpcae/gello_teleop/smolvla_edge_deploy/onnx
  export SMOLVLA_GPU_LIBS="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia"
  export LD_LIBRARY_PATH="$SMOLVLA_GPU_LIBS/cu13/lib:$SMOLVLA_GPU_LIBS/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  python -m smolvla_edge_deploy.edge.autonomy \
    --models "$SMOLVLA_MODELS" --execute --confirm-fixed-task \
    --fixed-diffusion-noise-seed 0 --record-runtime-package
  ```

  Expected: 启动时打印 `/media/kaly-guo/gello_data/smolvla_diagnostics/run_<time_ns>`；操作者在现场确认
  场景、急停和示教器后短时执行，任一风险优先实体急停或 Ctrl+C；停止后按 runbook 检查包，勿提交该数据。

## Self-review

- Spec coverage: Task 1 覆盖 request-ID 精确关联；Task 2 覆盖独立目录、JPEG 80、NPZ/JSONL schema、背压与写失败；Task 3 保证 JPEG 来自 worker 实际消费 snapshot；Task 4 覆盖完整 raw chunk、50 Hz normal/hold/servo-hold telemetry 与关闭顺序；Task 5 覆盖默认关闭、外盘默认路径、启动门控和现场说明；Task 6 覆盖离线回归与操作者控制的真机验证。
- Safety coverage: 每个 task 都保留 `RealBackend.step()`/SafetyFilter 路径；没有新增直接 servoJ、自动真机执行、无界队列或控制线程 JPEG 编码。
- Type consistency: `request_id` 和 `image_enqueued` 在 Task 1 定义，Task 2/3/4/5 使用同名字段；`runtime_package_path` 仅由 Task 3 的 worker 启动接口消费；`RuntimePackageRecorder` 的四个方法均在 Task 2 定义后由 Task 4/5 调用。
- Placeholder scan: 已逐项检查；所有实现、测试、命令和提交均给出明确的文件路径、接口或代码，未留下待填实现项。
