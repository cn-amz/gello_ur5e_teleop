# AG95 几何默认安装 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 新增可单独启动的 UR5e + AG95 + D435i 几何检查仿真，并显示/报告 AG95 夹持中心相对法兰的位姿。

**Architecture:** 将默认安装变换与中点计算放在无硬件依赖的 `teleop/ag95_geometry.py`。MuJoCo XML 只提供 AG95 网格和参考 site；查看器使用既有 UR5e 家位并在运行时把 AG95 挂到 `wrist_3_link`。原 2F-85 场景不修改。

**Tech Stack:** Python 3、NumPy、MuJoCo、pytest、MuJoCo XML。

## Global Constraints

- `flange_T_ag95_base` 默认必须为单位变换。
- 不连接 RTDE、GELLO、D435i 硬件或 DH 夹爪总线。
- 不改 `scene_ur5e_gripper.xml`、`gello_teleop.py` 或 2F-85 控制路径。
- AG95 几何来自 DH Robotics AG95 URDF 的 visual STL，比例固定为 `0.001`。
- `ag95_pinch` 是左右指尖参考点的中点，距离由 MuJoCo FK 输出。

---

### Task 1: AG95 几何数学接口

**Files:**
- Create: `teleop/ag95_geometry.py`
- Test: `teleop/test_ag95_geometry.py`

**Interfaces:**
- Produces: `DEFAULT_FLANGE_T_AG95_BASE: np.ndarray`, `midpoint(left, right) -> np.ndarray`, `relative_translation(reference, target) -> np.ndarray`.

- [ ] **Step 1: Write the failing test**

```python
from teleop.ag95_geometry import DEFAULT_FLANGE_T_AG95_BASE, midpoint

def test_default_mount_is_identity_and_pinch_is_tip_midpoint():
    assert np.allclose(DEFAULT_FLANGE_T_AG95_BASE, np.eye(4))
    assert np.allclose(midpoint(np.array([0.02, 0.0, 0.2]),
                                np.array([-0.02, 0.0, 0.2])),
                       np.array([0.0, 0.0, 0.2]))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest teleop/test_ag95_geometry.py -v`
Expected: FAIL because `teleop.ag95_geometry` does not exist.

- [ ] **Step 3: Write minimal implementation**

```python
DEFAULT_FLANGE_T_AG95_BASE = np.eye(4)

def midpoint(left, right):
    return (np.asarray(left, dtype=float) + np.asarray(right, dtype=float)) / 2.0
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest teleop/test_ag95_geometry.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add teleop/ag95_geometry.py teleop/test_ag95_geometry.py
git commit -m "feat: define AG95 default geometry mount"
```

### Task 2: AG95 MuJoCo model and scene

**Files:**
- Create: `assets/ag95/*.STL`
- Create: `models/ag95.xml`
- Create: `scenes/scene_ur5e_ag95_d435i.xml`
- Test: `teleop/test_ag95_geometry.py`

**Interfaces:**
- Consumes: visual STL files from the DH Robotics AG95 URDF package.
- Produces: model body `ag95_base_link`; sites `ag95_left_tip`, `ag95_right_tip`, `ag95_pinch`.

- [ ] **Step 1: Write the failing test**

```python
def test_ag95_scene_loads_and_exposes_reference_sites():
    model = mujoco.MjModel.from_xml_path(scene_path())
    for name in ("attachment_site", "ag95_base_link", "ag95_left_tip",
                 "ag95_right_tip", "ag95_pinch"):
        lookup(model, name)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest teleop/test_ag95_geometry.py::test_ag95_scene_loads_and_exposes_reference_sites -v`
Expected: FAIL because the scene file does not exist.

- [ ] **Step 3: Write minimal implementation**

Copy six local source visual STL files from the DH Robotics AG95 Git object into `assets/ag95/`; add static open-pose mesh bodies in `models/ag95.xml`, and include them from the new scene.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest teleop/test_ag95_geometry.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add assets/ag95 models/ag95.xml scenes/scene_ur5e_ag95_d435i.xml teleop/test_ag95_geometry.py
git commit -m "feat: add AG95 geometry inspection scene"
```

### Task 3: AG95 geometry viewer

**Files:**
- Create: `teleop/view_ag95_geometry.py`
- Modify: `teleop/test_ag95_geometry.py`

**Interfaces:**
- Consumes: `UR5E_HOME`, `DEFAULT_FLANGE_T_AG95_BASE`, AG95 scene sites.
- Produces: `configure_ag95_default_mount(model) -> None`, `describe_ag95_geometry(model, data) -> str`.

- [ ] **Step 1: Write the failing test**

```python
def test_default_mount_reports_pinch_relative_to_flange():
    model, data = load_default_ag95_scene()
    configure_ag95_default_mount(model)
    mujoco.mj_forward(model, data)
    report = describe_ag95_geometry(model, data)
    assert "attachment_site_T_ag95_pinch" in report
    assert "distance=" in report
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest teleop/test_ag95_geometry.py::test_default_mount_reports_pinch_relative_to_flange -v`
Expected: FAIL because the viewer helpers do not exist.

- [ ] **Step 3: Write minimal implementation**

The CLI sets the six UR5e qpos values to `UR5E_HOME`, parents `ag95_base_link` to `wrist_3_link` at identity pose, enables enlarged site frames, prints the site-relative translation and distance, then launches a passive viewer.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest teleop/test_ag95_geometry.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add teleop/view_ag95_geometry.py teleop/test_ag95_geometry.py
git commit -m "feat: add AG95 geometry viewer"
```

### Task 4: Operation documentation and verification

**Files:**
- Modify: `docs/OPERATION.md`
- Test: `teleop/test_ag95_geometry.py`

**Interfaces:**
- Consumes: `python teleop/view_ag95_geometry.py` entry point.
- Produces: copyable simulation command and stated geometry constraints.

- [ ] **Step 1: Write the failing test**

```python
def test_operation_guide_documents_ag95_viewer():
    guide = operation_guide_path().read_text()
    assert "python teleop/view_ag95_geometry.py" in guide
    assert "单位变换" in guide
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest teleop/test_ag95_geometry.py::test_operation_guide_documents_ag95_viewer -v`
Expected: FAIL because the command is absent.

- [ ] **Step 3: Write minimal implementation**

Add the AG95 geometry command below `python teleop/gello_teleop.py`; state that it uses identity flange-to-base mounting, does not command hardware, and prints the geometric pinch distance instead of changing the pendant TCP.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest teleop/test_ag95_geometry.py -v`
Expected: PASS.

- [ ] **Step 5: Run full relevant verification and commit**

```bash
python -m pytest teleop/test_ag95_geometry.py teleop/real/test_sim_regression.py -v
git add docs/OPERATION.md teleop/test_ag95_geometry.py
git commit -m "docs: add AG95 geometry viewer command"
```

