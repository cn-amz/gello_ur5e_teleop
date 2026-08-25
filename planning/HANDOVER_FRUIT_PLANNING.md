# 水果抓取规划交接

更新时间：2026-08-17。本文只描述当前水果规划基线、已知限制与下一步工作顺序；不改变现有场景、夹爪或训练代码。

> ⚠️ 若你是来接手「AG95 物理夹住香蕉（physical_grasp=REACHED）」：**先读本页的 2026-08-17 最新状态和当前可用基线**。文末「AG95『物理抓取香蕉』专项调试记录」只保留早期失败模式和探针数据；其中部分模型文件与参数已经过时，不能覆盖顶部的当前状态。

## 2026-08-13 后续复核：缺失内连杆已补齐

- 已从 `ian-chuang/dh_ag95_gripper_ros2` 的 `dh_ag95_macro.xacro` 对照供应商机构；其中
  `inner_knuckle_to_finger_joint` 明确是闭合运动链的第二销点。水果场景现包含
  `models/ag95_vendor_closed_loop.xml`，左右两侧都有真实 `inner_knuckle` link，并用 MuJoCo
  `connect` equality 恢复 Xacro 中只能用 SDF 表达的闭环销。
- 六个关节共享一个开度坐标。`planning.test_ag95_physical` 已覆盖 0/25/50/75/100% 开度，左右
  两组闭环销点误差均小于 `1e-7 m`，两块指垫在全行程保持平行；开口中心距约从 106.7 mm
  收至 13.2 mm。
- 旧的“香蕉抬起”会误报：刚性位置驱动夹爪会先后撞击两侧并把轻质胶囊弹出，香蕉靠初速度短暂
  跟随，抬升后实际已无指垫接触。现成功判据必须先检测左右指垫接触，并在接触后锁定开度。
- 为避免位置驱动闭环继续向物体注入数值能量，双侧接触会启用**接触验证的运输约束**，张开即解除。
  终端模式为 `CONTACT_VALIDATED_CONSTRAINT`。它解决仿真流程稳定性，但不是纯接触动力学或真机
  力控验收，不能再沿用旧文档中“不会硬附着”的描述。
- 按 `docs/GRASPNET.md` 的独立 GraspNet 环境运行完整流程，seed 0/1/2/3 均在第一个候选完成抓取、
  0.2627 m 抬升、转运和入盒；`contact_stop_q=0.6173–0.6175`，香蕉到夹持中心约 7.9 mm。

文末旧专项记录保留为失败历史，其中关于“仍使用旧 AG95、没有内连杆、禁止任何运输约束”的结论
已经过时；后续判断以本节和当前代码为准。

## 2026-08-17 最新状态：显示基线已恢复，准备进入随机化与训练

- 当前水果场景仍使用 `models/ag95_vendor_closed_loop.xml`，末端位姿、左右指垫平行度和闭环销点
  均通过现有物理回归检查。完整命令
  `MUJOCO_GL=egl python -m planning.sim_graspnet_pick_place --viewer` 已验证输出
  `pick_place=SUCCESS`，香蕉抬升约 `0.2624 m`。
- 之前 viewer 中只显示“碰撞球”的根因已经定位：XML 的网格几何写了 `mesh="..."`，但没有显式
  写 `type="mesh"`，MuJoCo 编译后按默认类型解释成 `mjGEOM_SPHERE`。当前所有 AG95 可视网格
  和金属碰撞网格已显式标注 `type="mesh"`，离屏 EGL 渲染已能看到夹爪本体、手指和内限位连杆。
- 该显示修复目前只作为可运行基线，不代表供应商 CAD、碰撞网格和真实 AG95 尺寸已经完成最终
  验收。当前末端结果正确，但后续仍需单独做 CAD/实物测量、碰撞体和摩擦参数校准；不要把当前
  `CONTACT_VALIDATED_CONSTRAINT` 成功率直接当成纯摩擦动力学或 sim-to-real 指标。
- `planning/test_ag95_physical.py` 新增了 `mjGEOM_MESH` 回归断言，防止后续再次把网格误编译为球体。

### 后续训练推进约定

先冻结上述香蕉单物体基线，再按以下顺序推进：

1. 扩展可复现域随机化，逐 episode 保存 seed、实际随机参数和失败原因；第一阶段只随机香蕉，不
   同时加入多种水果或干扰物。
2. 建立统一 episode 记录：双 RGB、腕部深度、相机标定、关节状态、GraspNet 候选、规划动作、
   关爪/抬升/入盒结果及接触信息，并保持 `SessionRecorder → LeRobot` 兼容。
3. 先用传统规划器作为教师，在多 MuJoCo 环境中训练受限关节残差策略；残差必须经过关节、碰撞、
   速度和工作空间安全门禁，不能绕过 `SafetyFilter`。
4. 训练和数据标签中明确区分 `CONTACT_VALIDATED_CONSTRAINT` 辅助成功与纯接触动力学成功，避免
   大模型学习到仿真运输约束这一特权机制。
5. 在随机化仿真和离线回放稳定后，再将成功 rollout、遥操作片段和人工纠偏数据用于已有
   SmolVLA checkpoint 的保守微调；真机阶段先采集，后做离线/批量 RL，不进行无约束在线探索。

验收重点：固定 seed 可重放、未见随机域成功率提升且碰撞率不增加；所有训练样本可追溯到场景参数、
感知输入、候选抓取、最终动作和任务结果。

## 当前可用基线

- 场景为 MuJoCo 中的 UR5e、AG95、腕部 D435i、外置 RGB、右侧香蕉和左侧纯白 A4 目标盒：`scenes/scene_desktop_fruit_pick_place.xml`。
- 任务几何的唯一配置源是 `planning/fruit_task.py`。香蕉 A4 随机域中心在 `(0.250, -0.450)` m，目标盒中心是其关于 `x=0` 的镜像；A4 内部尺寸为 `210 × 297` mm。
- 确定性起点为了让腕部相机看见香蕉，将香蕉置于 `(0.08, -0.45)` m；启用 `domain_randomization=True` 后，香蕉会在右侧 A4 域内随机化。
- 腕部 RGB-D 已能生成香蕉目标点云，预训练 GraspNet 能产生候选抓取，且候选已经过目标邻近、GraspNet 碰撞、预抓取路径碰撞和“质量减运动距离”排序。相关入口：`planning/sim_graspnet_pregrasp.py`、`planning/sim_graspnet_top5_review.py`。
- `planning/sim_graspnet_pick_place.py` 已有“候选 → 预抓取 → 下探 → 关爪 → 抬升 → 高位转运 → 入盒 → 松爪”的仿真执行骨架。它要求先检测左右指垫接触，再启用仿真运输约束；张开后解除。
- SmolVLA 契约保持为 7 维：`[q0, q1, q2, q3, q4, q5, gripper_closedness]`。其视觉输入仍应为腕部 RGB + 外置 RGB；深度只能供传统感知/抓取规划使用，不加入 SmolVLA 输入维度。

## AG95：当前模型与处理边界

水果场景现使用 `models/ag95_vendor_closed_loop.xml`。供应商 outer knuckle、finger、inner knuckle
和 pad 网格均已装入；每侧缺失的内限位连杆通过第二销点 `connect` 闭合。六关节联动测试证明闭环
销点重合且指垫全程平行。

当前边界：

- 机构几何/FK 可用于相机、TCP、预抓取、轨迹碰撞和夹口检查，但尺寸仍须与手中实物复测。
- 水果只与两块柔顺指垫碰撞；金属连杆仍参与桌面/白盒碰撞，但排除与香蕉的二次碰撞。
- 稳定搬运依赖左右指垫接触触发的运输约束，因此不能把结果当作纯 MuJoCo 摩擦抓取、力控或
  sim-to-real 成功率。真机前仍需标定 TCP、实际闭合宽度、指垫摩擦和夹持力。
- 可视 mesh 必须保留显式 `type="mesh"`；仅检查 `geom_dataid >= 0` 不足以证明 viewer 会渲染网格。
  当前显示已恢复，但网格外形/碰撞体仍按“待 CAD/实物复核”处理。
- 可用 `python -m planning.inspect_ag95_physical` 查看机构，用
  `MUJOCO_GL=egl python -m planning.test_ag95_physical` 验证闭环和平行度。

`77b1f2d` 及旧 `models/ag95_fruit_pick.xml` 仅供失败历史回溯，不应恢复或 cherry-pick 到当前水果场景。

## 当前特权信息

目前 `PickPlaceEnv` 的扁平观测、奖励和成功判定直接读取 MuJoCo 状态：

- 香蕉位置/速度取自 `banana_free` 的 `qpos/qvel`。
- 目标盒位置取自 `TARGET_BIN_CENTER_XY` 和 `BIN_CENTER` 常量。
- `sim_graspnet_pick_place.py` 也直接用 `TARGET_BIN_CENTER_XY` 生成盒上方转运与释放点。

这些信息适合训练教师策略、构造奖励和离线评估，但不等同于真实感知。不能直接把使用这些量的策略或规则部署到真机。

## 下一步工作

### 1. 扩展随机水果任务与数据采集

先保留“右侧可抓取物、左侧 A4 盒”的工作空间约束，再扩展随机性。

1. 将香蕉的位置、朝向、尺寸、质量、摩擦、光照、桌面纹理、腕部/外置相机扰动写成可复现实验配置；每个 episode 保存 seed 和实际参数。
2. 将水果从当前只有 `banana` 的 `FRUIT_SPECS` 扩展为可选任务对象，例如苹果、橙子、梨。每种水果需要同时新增：场景中的 free joint/visual/collision 几何、`FruitSpec`、安全的 spawn 高度、目标分割类别和夹爪宽度/接近策略。
3. 不要同时把多种水果堆进第一版任务。先做到“每 episode 随机选择一种水果，场景中只激活目标物”，再加入干扰物。
4. 采集双 RGB、腕部深度、相机内外参、关节状态、候选抓取、规划轨迹、关爪结果、抬升结果、放置结果与失败原因；保持与现有 `SessionRecorder → LeRobot` 格式兼容。

验收：固定 seed 可重放；随机 banana 成功覆盖整个 A4 域；新增水果不会破坏香蕉基线；每条数据都能关联到任务、感知和执行结果。

### 2. 将目标盒从特权坐标改为感知结果

目标是让执行器只消费感知模块输出，而不是读取 `TARGET_BIN_CENTER_XY`。

1. 定义感知输出契约：`target_object_pose`、`target_mask/置信度`、`box_pose`、`box_inner_polygon`、时间戳、坐标系和有效性标记。传统抓取可使用 RGB-D；SmolVLA 保持双 RGB 和既有 7D 状态。
2. 第一版盒子为纯白、固定尺寸，可用外置 RGB 检测白色矩形，再用 RealSense 深度或已标定相机外参估计桌面平面与盒子位姿。不能假设颜色阈值足够鲁棒；要记录检测置信度和失败状态。
3. 感知模块输出统一转换到机器人 base frame。规划模块只读取该输出；仿真中可用真值生成“感知适配器”作单元测试，但执行路径不得直接依赖真值。
4. 逐步替换三处特权使用：观察向量、奖励/成功标签、`sim_graspnet_pick_place.py` 的转运/释放点。训练时允许真值保留在 `info` 或 teacher reward，部署观测必须不含真值。

验收：关闭真值适配器后，仿真仍能从双 RGB/RGB-D 找到香蕉和盒子，生成 base-frame 抓取/放置目标；感知失败时安全停止或重新观测，不使用默认固定盒坐标继续运动。

### 3. 传统感知—规划—执行闭环

目标闭环为：`RGB-D / 双 RGB → 目标与盒子感知 → GraspNet 候选 → 候选/路径碰撞筛选 → 执行 → 再观测确认`。

1. 保持 GraspNet 只生成候选；加入可达性、AG95 实际宽度、桌面/盒子/机器人碰撞、关爪后抬升和转运路径等筛选。
2. 第一版可继续用现有 MuJoCo DLS IK 作为回退；在机构确认后接入 Pinocchio 求 FK/Jacobian/IK，并用独立的 OMPL 生成预抓取、撤离、转运关节路径。ROS 不是前置条件。
3. 抓取、抬升、放置均应有状态确认：目标是否仍在目标点云/夹爪附近、是否抬升、是否在盒内；失败进入重新观测或下一个候选，而不是继续执行。
4. AG95 机构未验收前，传统闭环的“真实抓取成功率”只作为软件流程指标，不作为 sim-to-real 成功率。

验收：记录每一候选被拒绝/失败的原因；固定 seed 的碰撞检查和轨迹可复放；感知丢失、路径碰撞、抓取失败均有明确且安全的恢复路径。

### 4. 仿真多环境残差强化学习

在传统规划动作上学习受限残差，而不是从零探索抓取。

1. 名义动作来自传统规划器或已验证的 SmolVLA action chunk，均保持 7D 契约。
2. 残差策略优先输出 6 个关节目标的小增量；夹爪维度先沿用名义开/关命令。只有在夹爪机构与接触模型验收后，再评估是否增加受限的第 7 维夹爪残差。
3. 合成动作使用现有的有界残差接口，叠加后逐关节裁剪至 UR5e 范围，并通过碰撞/速度/工作空间门禁；不允许策略绕过 `SafetyFilter` 或规划器硬约束。
4. 训练采用多 MuJoCo 环境并行和域随机化。奖励以任务结果为主：感知有效、无碰撞到达、有效闭合、抬升、入盒、平稳性与动作幅度惩罚。真值只可用于训练奖励/标签，策略观测逐步切到感知输出。
5. 评估必须区分：已知几何教师、带感知噪声、仅感知输入、未见随机域和失败恢复五组；报告成功率、碰撞率、平均重规划次数与残差范数。

验收：残差策略在未见随机域优于名义策略，并且不增加碰撞率；若收益不明显，保持规划器基线，不为 RL 强行替换安全逻辑。

### 5. SmolVLA 执行与强化学习微调

已有一次遥操作 SmolVLA 微调和验证，应在该 checkpoint 上继续，而不是回到基础模型。

1. 先建立与传统闭环一致的仿真执行评测：双 RGB、7D 状态/动作、统一任务结果、统一数据记录。
2. 用遥操成功片段、传统规划成功 rollout 和人工纠偏数据继续监督微调；动作仍是 6 关节目标 + 夹爪闭合度。
3. RL 微调以保守方式进行：先在仿真中做带 KL/行为克隆约束的离线或批量更新，或固定 SmolVLA 只学习残差；不要直接对真机做无约束在线策略探索。
4. 真机阶段先执行和采集，再做 TD3+BC/IQL 等离线/批量残差更新；每次新策略均先经离线回放、MuJoCo 镜像和限幅 dry-run 才可下发。

验收：与当前已验证 checkpoint 比较成功率、动作偏差、安全门禁触发率和恢复成功率；维度、相机顺序、归一化和夹爪编码必须与现有部署契约一致。

## 推荐执行顺序

1. 固化当前香蕉感知—候选—预抓取基线并采集日志。
2. 完成香蕉 A4 随机化，再逐个加入其他水果和数据集。
3. 单独解决并验收 AG95 CAD/mesh/碰撞/插销机构；在通过前不将“物理抓取”作为主要指标。
4. 建立香蕉与白盒的感知输出契约，移除执行路径对盒子和香蕉真值坐标的依赖。
5. 完成传统感知—规划—执行—再观测闭环及失败恢复。
6. 多环境仿真训练受限关节残差策略。
7. 在已有遥操微调的 SmolVLA checkpoint 上做仿真执行、保守微调和残差协同。
8. 最后进入真机：先只执行/采集，再离线残差 RL 与保守 SmolVLA RL 微调。

## 常用验证入口

```bash
cd /home/kaly-guo/CodeSpcae/gello_teleop
conda activate /media/kaly-guo/gello_data/envs/graspnet

# 只检查腕部 RGB-D、香蕉分割和 GraspNet 候选
MUJOCO_GL=egl python -m planning.sim_graspnet_pregrasp

# 查看前五个候选的预抓取/下探，夹爪保持打开
python -m planning.sim_graspnet_top5_review --viewer --hold-seconds 3

# 当前抓取—放置执行骨架；当前可作为随机化前的确定性基线
python -m planning.sim_graspnet_pick_place --viewer
```

---

# 附：AG95「物理抓取香蕉」专项调试记录（2026-08-13 历史记录）

> 本节保留早期从「所有动作都抓不上」调试到「夹得住但抬不起来/close 就滚走」的实测记录，供追溯失败模式。**上一节所有「下一步」均未做**；其中提到的 `models/ag95_fruit_pick.xml`、旧 AG95 和“当前水果场景已切换”的描述属于历史快照，不应覆盖本文顶部的 2026-08-17 当前状态。

## 验收目标

`physical_grasp = REACHED`，即 `sim_graspnet_pick_place.py` 里 `execute_candidate` 的 close→lift 后：

- `banana_lifted`：香蕉 z 抬升 ≥ `min_lift_distance`(0.02)；
- `banana_near_pinch`：香蕉到夹爪 pinch ≤ `grasp_distance`(0.08)。

也就是香蕉必须被两块 pad **真夹住**并随夹爪抬升，不能靠焊接/附着/视觉伪装。

## 已落盘的改动（相对 77b1f2d 基线）

1. **`models/ag95_fruit_pick.xml`**（水果场景专用，复制自 `ag95.xml` + 两块指尖碰撞 pad，`scenes/scene_desktop_fruit_pick_place.xml:16` 已 include）：
   - pad：`type="box" size="0.006 0.02 0.012"`，local pos `(0.010, 0, 0.0163)`，`quat="0.9472 0 0.3206 0"`（全闭时面垂直）；
   - pad 接触：`condim="3" solref="0.05 1" solimp="0.95 0.99 0.001" friction="1.2"`（软接触，模拟橡胶指尖）；
   - 四连杆 `connect` 闭合约束：`solref="0.003 1"`（必须硬，否则默认软约束让插销分离、出现虚假 29.8mm 全闭间隙）；
   - `gripper_fingers` 执行器：`forcerange="-8 8"`（±2 无夹紧力、±20 过冲挤飞香蕉）。
2. **`planning/pick_place_env.py` `__init__`（模型加载后）**：对 4 个夹爪关节设硬限位 `jnt_solref=[0.004,1]`、`jnt_solimp[0:3]=[0.9,0.95,0.001]`。**注意：XML `<joint solref=...>` 在本 MuJoCo 版本会 schema 报错，只能在代码里设**（`pick_place_env.py:145-155`）。

## 关键绑定/坑（务必先读）

- `m.geom_pos`/`m.geom_quat` 写入是分离副本，**不会同步到 C 模型**；只有 XML 烘焙的 quat 和 `data.qpos` 写入会同步，`mj_forward`/`mj_step` 会从 qpos 重算 `geom_xpos`。
- `env.step`（`cartesian_delta` 模式）**每个子步都把夹爪闭合度瞬移**到 `ctrl/255`（`_set_visual_ag95_closedness` 把 4 个关节 qpos 置为 `0.6524·c`）。所以「全闭」是**运动学强制**，不是力矩控制。
- `close_gripper_and_hold` = 25×`env.step([0,0,0,1.0])` + `settle_ag95_gripper(255.0)`（瞬移一次）。
- `trajectory_collision_guard`（`sim_graspnet_pregrasp.py:331`）：**open 阶段禁止 ag95↔banana 接触**；close/lift 阶段允许 ag95↔banana、禁止 ag95↔table/bin；禁止 ag95 自碰撞。匹配 body 名 `{"table","bin"}`（几何名是 `table_top`，body 是 `table`）。
- 候选筛选有 `PINCH_Z_MIN_M=0.625 / PINCH_Z_MAX_M=0.655`（`sim_graspnet_pregrasp.py:45-46`）：**管道不会尝试 pinch z < 0.625**。

## 机构几何关键数据（纯 FK，c=1）

- 全闭时 pad 内面间隙 vs pad 安装 local-x `lx`：`0.015→40.3mm`、`0.012→35.6`、`0.010→32.4`、`0.008→29.2`；打开间隙 ≥115mm。香蕉 34mm → **lx 必须 ≤ ~0.010 才真夹得住**（当前 0.010，两侧各 0.8mm 干涉）。
- pads 相对 pinch site 的 world z：**开 +20mm、全闭 +13mm**（实测多组一致）；闭合中途还有 ~6mm 瞬态下探（把 pads 拉到比全闭位更低）。
- pad world z 与 local z 映射（全闭姿态）：`Δworld_z ≈ -0.693·Δlocal_z`。

## 香蕉几何（`scenes/scene_desktop_fruit_pick_place.xml:77-89`）

- body `pos=(0.08,-0.45,0.655)`、`quat` rot_z 90°；落到桌面后 body z=0.624。
- 3 个 capsule `size=0.017`、`friction="1.2 0.01 0.001"`、`mass=0.12kg`。
- **中间直段 capsule 轴线在 body 系 local z=0.008 → world z = 0.624+0.008 = 0.632（香蕉真正的中心轴高度，不是 body 的 0.624！）**。直段跨 world y[-0.476,-0.420]；两侧是斜 cap，接触斜 cap 会把香蕉往 ±y 顶走。

## 失败模式（按发现顺序，全部实测）

1. 全闭合 pads 蹭桌 → guard REJECT。修复：pad local z `0.025→0.0163`（world +6mm）。
2. GraspNet 候选姿态使 pads y 向不对称（开缝 ~4mm）→ 香蕉被顶走。修复：用 home 旋转 `rot=[[-1,0,0],[0,1,0],[0,0,-1]]`（x 对称闭合），pinch 吸附香蕉中心。
3. 执行器 ±20 太强，把关节推到 ~0.74（越过 0.6524 限位）→ pads 过闭到 ~3mm → 抬升中挤飞香蕉。修复：±8 + 硬限位。
4. 硬 connect 后全闭间隙暴露为 40.3mm（lx=0.015）> 香蕉 34mm → 根本夹不住。修复：lx 收窄。
5. lx=0.008（29.2mm）：close 夹持建立（padN 5-25N），但抬升中过闭把香蕉挤掉。
6. pads 软接触（solref 0.05）：静止时对称夹住（8 触点，padN 7-17.5N），但 260mm 抬升每子步强制全闭 → pads 过闭到 1mm → 香蕉滑脱。
7. 硬限位 + lx=0.010（32.4mm）+ 软 pads：close 不再过闭，但香蕉**在 close 中被挤出**（滑到 [0.148,-0.414]）。定位：pads 全闭 z≈0.644，比香蕉轴 0.632 高 12mm → 接触角 `sin⁻¹(12/17)=45°`，强烈下压 → 香蕉沿长度方向喷出。
8. pinch 降到 0.619（想抓在轴线上）：close REJECTED——pads 闭合中途下探到 z=0.626（底 0.614 < 桌面 0.615）蹭桌。
9. pinch 0.625（管道下限）：close OK，但香蕉在 close 中被挤到 [-0.078,-0.418]（向左前滚走），padN 空。原因：pads 全闭仍在 z≈0.638，比轴高 6mm（20°），下压滚动矩仍在。

## 根本矛盾

香蕉中心轴 z=0.632 太低；pads（半高 0.012，装在 distal body local z=0.0163，全闭时比 pinch site 高 13mm）够不到轴心：

- 要清桌（pad 底 > 0.615，且含 ~6mm 瞬态下探），pads 最低只能到 z≈0.633；
- 要夹在轴心（z=0.632，水平力、不滚），pads 必须到 0.632；
- 两者只差 ~1mm，且**任何 >0 的轴距偏差都会给香蕉一个滚动矩**，把它沿长度方向顶出去。

## 下一步建议（按成功率排序）

**路径 A（推荐，改动最小、理论上闭环）：垫片变薄 + 垫片下移，让 pads 全闭时正好抓在香蕉轴线 0.632。**
1. pad `size` 半高 `0.012 → 0.006`（薄一半，桌距余量 +6mm）；
2. pad local z `0.0163 → 0.025`（world 下移 ~6mm，`Δworld≈-0.693·Δlocal`），此时全闭 pads 到 ~0.632；
3. pinch 保持 0.625（管道下限）或经 FK 精确标定后取 0.619-0.625；
4. 保留：lx=0.010、软 pads、硬限位、±8、home rot、pinch 吸附香蕉中心。
   预计：全闭 pad 底 = 0.632-0.006 = 0.626，即使瞬态下探 6mm 也仍 >0.615；接触在轴线 → 水平挤压 → 摩擦（μ=1.2）hold 0.12kg 香蕉。
   注意：改完先用纯 FK 标定「pinch z ↔ pads 全闭 z」与「瞬态下探幅度」，再跑 `probe_reallift.py`。

**路径 B（最稳、工作量大）：给 pads 加「C 形兜」**——每块 pad 内侧加底沿 + 两侧挡边（各一个小 box），香蕉塞进兜里沿长度方向也出不去，即使挤压点略高于轴线也不怕。接近时兜朝外（打开态）不碰香蕉即可（open 阶段 guard 禁 ag95↔banana，兜必须缩在 pad 面内）。这是真 AG95 指尖的形态。

**路径 C（验证性）：接受 6mm 轴距（20°）但消除滚动矩**——把夹持点放到香蕉下方（pad 下沿略低于轴线），让下压力压到桌面上而不是让香蕉滚。等价于把 pad 再调低、底沿贴近桌面，需精确控制不蹭桌。

## 调试探针（均在 /tmp）

- `probe_reallift.py`：完整复刻 `execute_candidate` 的 close+settle+lift，带 tip/pads/banana/padN 接触力/table 接触打印。改 pinch z 用 `sed -i 's/0\.625/0.XXX/'`。
- `probe_xtune.py`：纯 FK 扫 pad local-x → 全闭间隙。
- `probe_fkiso.py`：隔离 FK 间隙是否依赖手臂姿态/香蕉存在。
- `probe_qpos.py`：close+settle 后检查关节 qpos、pad 间隙、再瞬移/步进的漂移。
- 运行：`MUJOCO_GL=egl PYTHONPATH=/home/kaly-guo/CodeSpcae/gello_teleop /media/kaly-guo/gello_data/envs/graspnet/bin/python /tmp/probe_reallift.py`

## 仍需清理（旧会话遗留，未核实）

- `pick_place_env.py` 中 `_pad_tilt_joints` 块可能已失效（曾尝试自由倾斜铰链被弃用），检查后可删除。
