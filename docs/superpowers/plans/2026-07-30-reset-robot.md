# 真机复位脚本 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 新增一个默认无运动、显式确认后将 UR5e 回到配对 HOME 位姿并张开夹爪的独立真机复位命令。

**Architecture:** `teleop.real.reset_robot` 只编排现有 `UR5eRTDE` 与 `DHGripper`；关节目标唯一来源是 `teleop.gello_teleop.UR5E_HOME`。核心流程以可注入的 robot/gripper 工厂实现，离线测试以假对象覆盖预览、成功、机械臂失败和夹爪失败分支；命令行层仅负责解析参数和退出码。

**Tech Stack:** Python 3.12、NumPy、ur_rtde（延迟导入）、pyserial（延迟导入）、现有离线脚本测试。

## Global Constraints

- HOME 目标必须直接导入 `teleop.gello_teleop.UR5E_HOME`，即 `[-90°, -90°, -90°, -90°, +90°, 0°]`。
- 默认命令绝不创建 RTDE 控制接口、绝不调用 `moveJ`、绝不向夹爪写寄存器；仅 `--execute` 允许真实运动。
- 大幅关节运动只能经 `UR5eRTDE.move_to_joints()`，不得调用 `servoJ`。
- 夹爪仅在 `move_to_joints()` 返回成功后以同步 `write_position_now()` 张开至
  `config.GRIPPER_POS_MAX`（1000）；独立脚本不得只调用需要后台线程的 `set_position()`。
- 任何路径都必须调用 robot/gripper 的 `disconnect()`；脚本不连接 GELLO、不启动 MuJoCo 查看器。
- 真实采集前仍必须运行 `python -m teleop.real.check_hardware`。

---

### Task 1: 实现可测试的复位编排器

**Files:**

- Create: `teleop/real/reset_robot.py`
- Test: `teleop/real/test_reset_robot.py`

**Interfaces:**

- Consumes: `teleop.gello_teleop.UR5E_HOME`, `teleop.real.config`, `UR5eRTDE`, `DHGripper`。
- Produces: `parse_args(argv=None) -> argparse.Namespace` 与 `run_reset(args, robot_factory=UR5eRTDE, gripper_factory=DHGripper, sleep=time.sleep) -> int`。
- `args` 具有 `execute: bool`、`robot_ip: str | None`、`speed: float`、`acceleration: float`、`settle: float`。

- [ ] **Step 1: 写默认预览的失败测试**

在 `test_reset_robot.py` 创建会记录调用的假对象，并断言预览路径不移动、不连接夹爪：

```python
def test_preview_only_reads_robot_and_never_opens_gripper():
    args = reset_robot.parse_args([])
    robot = FakeRobot()
    code = reset_robot.run_reset(args, robot_factory=lambda **_: robot,
                                 gripper_factory=FailIfConstructed,
                                 sleep=lambda _: None)
    assert code == 0
    assert robot.connected is True
    assert robot.moves == []
    assert robot.disconnected is True
```

- [ ] **Step 2: 运行测试并确认因模块不存在而失败**

Run: `python teleop/real/test_reset_robot.py`

Expected: 失败并指出 `teleop.real.reset_robot` 尚不存在。

- [ ] **Step 3: 写最小编排实现**

在 `reset_robot.py` 创建参数解析和 `run_reset`。预览时构造 `UR5eRTDE(..., dry_run=True)`、调用 `connect()` 和 `get_joint_positions()`、打印目标和最大差值后断开。执行时构造 `UR5eRTDE(..., dry_run=False)`、调用 `connect()` 与：

```python
ok = robot.move_to_joints(UR5E_HOME, args.speed, args.acceleration)
if not ok:
    return 1
gripper = gripper_factory()
gripper.connect()
if not gripper.write_position_now(config.GRIPPER_POS_MAX):
    return 1
```

在 `finally` 中按是否已创建分别断开 gripper 和 robot。夹爪轮询 `get_position()`/`get_grip_status()`，当位置至少为 `990` 或状态为 `1` 时成功；超过 `args.settle` 返回 1。

- [ ] **Step 4: 运行默认预览测试并确认通过**

Run: `python teleop/real/test_reset_robot.py`

Expected: 默认预览测试通过，且没有串口、网络或硬件依赖。

- [ ] **Step 5: 扩展失败测试覆盖执行顺序与资源释放**

在同一测试脚本加入如下可独立断言：

```python
def test_execute_moves_home_then_opens_gripper():
    args = reset_robot.parse_args(["--execute", "--settle", "0"])
    robot, gripper = FakeRobot(move_ok=True), FakeGripper(position=1000)
    code = reset_robot.run_reset(args, robot_factory=lambda **_: robot,
                                 gripper_factory=lambda: gripper,
                                 sleep=lambda _: None)
    assert code == 0
    assert np.allclose(robot.moves[0][0], UR5E_HOME)
    assert gripper.writes == [1000]
    assert robot.disconnected and gripper.disconnected

def test_failed_move_never_constructs_or_opens_gripper():
    args = reset_robot.parse_args(["--execute"])
    robot = FakeRobot(move_ok=False)
    code = reset_robot.run_reset(args, robot_factory=lambda **_: robot,
                                 gripper_factory=FailIfConstructed,
                                 sleep=lambda _: None)
    assert code == 1
    assert robot.disconnected

def test_gripper_timeout_returns_failure_and_releases_both():
    args = reset_robot.parse_args(["--execute", "--settle", "0"])
    robot, gripper = FakeRobot(move_ok=True), FakeGripper(position=0, status=0)
    code = reset_robot.run_reset(args, robot_factory=lambda **_: robot,
                                 gripper_factory=lambda: gripper,
                                 sleep=lambda _: None)
    assert code == 1
    assert robot.disconnected and gripper.disconnected
```

- [ ] **Step 6: 运行扩展测试并确认失败原因正确**

Run: `python teleop/real/test_reset_robot.py`

Expected: 新增执行、失败与超时断言在对应实现缺失时失败，而不是出现硬件连接错误。

- [ ] **Step 7: 完成轮询与执行实现**

补齐 `--execute` 路径、1000 的张开指令、到位轮询、非零错误码和 `KeyboardInterrupt` 清理。`main()` 使用 `sys.exit(run_reset(parse_args()))`，且不吞掉 `UR5eRTDE.connect()` 的就绪异常。

- [ ] **Step 8: 运行复位模块离线测试并确认通过**

Run: `python teleop/real/test_reset_robot.py`

Expected: 四项行为全部 PASS，输出不访问实际 `/dev` 或 `192.168.1.10`。

- [ ] **Step 9: 提交该可测试功能**

```bash
git add teleop/real/reset_robot.py teleop/real/test_reset_robot.py
git commit -m "feat: add safe robot reset command"
```

### Task 2: 接入 L0 门禁并更新采集操作说明

**Files:**

- Modify: `teleop/real/run_tests.py`
- Modify: `docs/QUICKSTART_REAL_DATA_COLLECTION.md`

**Interfaces:**

- Consumes: `teleop/real/test_reset_robot.py` 的无硬件退出码。
- Produces: L0 输出中的 `reset command (offline)` 测试条目，以及用户可复制的复位命令。

- [ ] **Step 1: 写 L0 注册的失败测试**

在 `test_reset_robot.py` 增加一个自检，使其导入 `teleop.real.run_tests` 并验证：

```python
def test_l0_runner_registers_reset_suite():
    assert ("reset command (offline)", ["test_reset_robot.py"]) in run_tests.SUITES
```

- [ ] **Step 2: 运行测试并确认尚未注册时失败**

Run: `python teleop/real/test_reset_robot.py`

Expected: 仅 L0 注册断言失败。

- [ ] **Step 3: 注册无硬件复位测试**

将下列条目加到 `teleop/real/run_tests.py` 的 `SUITES`：

```python
("reset command (offline)", ["test_reset_robot.py"]),
```

保留既有 suites 顺序；将条目放在 `DH gripper (offline)` 后、`real backends` 前。

- [ ] **Step 4: 运行复位测试并确认通过**

Run: `python teleop/real/test_reset_robot.py`

Expected: L0 注册断言和既有复位断言全部 PASS。

- [ ] **Step 5: 更新快速采集说明**

在 `docs/QUICKSTART_REAL_DATA_COLLECTION.md` 的推荐启动顺序中，L1 后、L2 前新增：

```bash
# 每条轨迹复位到配对 HOME；默认命令只预览，带 --execute 才运动
python -m teleop.real.reset_robot
python -m teleop.real.reset_robot --execute
```

紧随其后说明：机械臂先到 `UR5E_HOME`，仅到位后夹爪才自动张开；若夹爪内仍夹有物体，确认该物体可在 HOME 位安全释放。

- [ ] **Step 6: 运行完整 L0 门禁与格式检查**

Run: `python teleop/real/run_tests.py && python -m py_compile teleop/real/reset_robot.py && git diff --check`

Expected: 全部 suites PASS、编译成功、无 diff 空白错误；不访问真机。

- [ ] **Step 7: 提交门禁与文档改动**

```bash
git add teleop/real/run_tests.py docs/QUICKSTART_REAL_DATA_COLLECTION.md
git commit -m "docs: add reset step to data collection workflow"
```
