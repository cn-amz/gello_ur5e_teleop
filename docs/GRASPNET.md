# GraspNet 仿真感知指南

本指南只覆盖“水果场景 RGB-D → 香蕉可见点云 → GraspNet 候选”的安全感知环节。
它不连接 RTDE、GELLO 或 AG95，绝不发送机械臂动作。总启动流程仍以
[操作指南](OPERATION.md) 为准。

## 环境与启动

GraspNet 使用独立的 Conda prefix 环境，避免把 CUDA / PointNet2 / Open3D 依赖混入
真机 `smolvla_ur5e` 环境：

```bash
cd /home/kaly-guo/CodeSpcae/gello_teleop
bash planning/setup_graspnet_runtime_env.sh
source /home/kaly-guo/anaconda3/etc/profile.d/conda.sh
conda activate /media/kaly-guo/gello_data/envs/graspnet

MUJOCO_GL=egl python -m planning.sim_graspnet_perception \
    --camera external --visualize
```

首次应使用 `external`。UR5e 的 home 姿态下，腕部 D435i 不在香蕉视场内。
环境和 pip/conda 缓存都位于 `/media/kaly-guo/gello_data/`；checkpoint 只在原位置引用，
不会复制到工作盘。

当前固定演示初始位已将香蕉从 `x=0.25 m` 移至右侧的 `x=0.08 m`，因此腕部 D435i 在
home 位即可看到香蕉；这只用于单帧腕部 RGB-D / GraspNet 管线检查。A4 随机域仍保持原有
右侧范围，随机任务中应先执行安全观察动作，而不能假设 home 位始终可见。

## 当前数据流

```text
MuJoCo 外置 RGB-D
  → 黄色香蕉掩码（仿真诊断用）
  → 完整工作区 20,000 点云 → GraspNet → 原始候选 → NMS
  → 与香蕉可见点的距离筛选 → 香蕉抓取候选
```

不要用重复采样的少量香蕉点直接喂给 GraspNet。模型需要桌面、盒子和障碍物构成的完整场景，
语义掩码只用于从场景级候选中筛出香蕉附近候选。

## 输出与候选数量

默认输出目录为 `/tmp/gello_graspnet_sim/`：

| 文件 | 内容 |
|---|---|
| `rgb.png`、`depth_m.npy`、`banana_mask.npy` | 原始 RGB-D 与仿真香蕉掩码 |
| `scene_cloud_camera.npy` | 送入 GraspNet 的 20,000 点完整场景云 |
| `banana_cloud_camera.npy` | 当前相机可见的香蕉点，不是完整香蕉 |
| `grasp_candidates_raw.npy` | GraspNet 原始候选 |
| `grasp_candidates_nms_all.npy` | NMS 后的全部候选 |
| `grasp_candidates_banana.npy` | 与香蕉可见点相距不超过阈值的候选 |

终端会输出 `raw`、`nms`、`banana_near` 三个数量。Open3D 窗口默认显示前 50 个
香蕉邻近候选，而不是只显示前 10 个。临时查看更多时可使用：

```bash
MUJOCO_GL=egl python -m planning.sim_graspnet_perception \
    --camera external --visualize --visualize-top-k 100
```

默认香蕉距离阈值为 `0.080 m`，用于覆盖夹爪中心相对表面的正常偏移。若候选仍偏少，
可先诊断而非盲目放宽：

```bash
# 仅用于诊断；阈值过大会混入桌面或盒子的候选，不能直接用于执行。
MUJOCO_GL=egl python -m planning.sim_graspnet_perception \
    --camera external --visualize --banana-distance-threshold 0.10
```

## 如何读 Open3D 画面

- 灰色：完整工作区输入点云。
- 黄色：外置相机当前可见的香蕉点云。
- 坐标轴：GraspNet 预测的夹爪姿态；仅是相机坐标系中的候选，尚未经过碰撞检查、相机→基座变换或 IK。
- 绿色线：香蕉可见点的 PCA 最长轴。
- 红色 A 点、蓝色 B 点：最长轴的两个可见极值点。

A/B 是**无语义端点**，不能解释为果柄或果尖。PCA 的轴存在正负二义性，代码只为稳定显示
固定了 A/B 的符号。若要判断“香蕉哪头朝上/果柄在哪头”，须接入果柄/果尖关键点检测或带类别的
语义分割模型；仿真的 object pose 只能用作训练和评估标签，不能作为部署时的感知输入。

## 点云为何仍缺失

单个 RGB-D 相机只能得到可见表面。香蕉背面被自身遮挡、接触桌面的区域和反射/边缘无有效深度的
区域不会因提高 RGB 分辨率而出现；分割只会让已有点属于香蕉，不会生成被遮挡的几何。

后续正确的补全路线是多视角融合：外置 RealSense 与腕部 D435i 在 2–3 个安全观察位姿采集深度，
用相机外参和 FK 将点云变换到机器人基座坐标系，做去噪/体素下采样/融合，再将融合场景送入
GraspNet。融合前必须先完成两台相机相对基座的标定；这也是仿真到真机都适用的流程。

## 下一步边界

本阶段只产生相机系 17 维候选：

```text
[score, width, height, depth, R(3×3), translation(3), object_id]
```

后续执行链应为：相机→基座变换 → 碰撞检查 → Pinocchio IK → OMPL 路径规划 →
`SafetyFilter`/`RealBackend`。候选并不是 UR5e 的 7 维关节动作，也不能绕过真机安全链路。

## 仿真预抓取 dry-run（夹爪不会闭合）

第一项执行验证使用腕部 RGB-D，默认取最高分香蕉邻近候选，转换到 MuJoCo 世界坐标系后，
只移动到其正上方 `12 cm` 的预抓取点。每一步都会强制 AG95 为张开；脚本没有下探、闭合、
物体附着、RTDE 或任何真机入口：

```bash
MUJOCO_GL=egl python -m planning.sim_graspnet_pregrasp
```

要观看机械臂运动，在有桌面显示的终端增加 `--viewer`。只有输出
`pregrasp_dry_run=REACHED` 后，才可以讨论下一步的下探与闭合；`NOT_REACHED` 或任何异常都必须
先处理坐标、可达性或碰撞问题。

第二级验证是在预抓取成功后，竖直下降到同一候选的抓取中心；AG95 仍被强制张开，既不闭合也
不模拟物体附着：

```bash
MUJOCO_GL=egl python -m planning.sim_graspnet_pregrasp --descend
```

必须同时出现 `pregrasp_dry_run=REACHED` 和 `descent_dry_run=REACHED`，才允许进入闭合设计。

第三级可运行仿真闭合与抬起的**流程调试**，且必须显式传入两个开关：

```bash
MUJOCO_GL=egl python -m planning.sim_graspnet_pregrasp \
    --descend --use-candidate-orientation --close-lift
```

当前完整 AG95 四连杆会先检测左右物理指垫接触；只有两侧均命中后才启用仿真运输约束，张开即解除。
`grasp_lift=SUCCESS` 因而表示“双侧接触已建立且约束搬运通过”，不是纯接触动力学、力控或真机夹持
验收结果。失败时必须停止，不能因成功输出而进入真机或宣称 sim-to-real 已验证。

`--use-candidate-orientation` 不是装饰选项：GraspNet 的旋转矩阵第一列是接近方向、第二列是
开口方向。脚本将其转换到 AG95 的“jaw-closing / height / tool-forward”坐标约定，并用 6-D IK
对齐。此前只按中心点、保持 home 位夹爪朝向的方式不能夹住香蕉。

## 前五候选姿态回放（建议先看）

在闭合任何一个候选前，先依次查看按 GraspNet 分数排序的前五个**无碰撞**姿态。每个候选都会从
干净的固定场景重新开始，执行定向预抓取与下探，但 AG95 全程保持张开；失败候选不会影响下一个候选：

```bash
# 有桌面显示的终端：依次停留 3 秒，观察每个下探姿态。
python -m planning.sim_graspnet_top5_review --viewer --hold-seconds 3
```

若仅需核对数值而不打开窗口，可使用：

```bash
MUJOCO_GL=egl python -m planning.sim_graspnet_top5_review
```

终端的 `candidate_rank=1..5` 会列出分数、预测开口、深度、中心和预抓取/下探是否可达。该入口
永远不会闭合或抬起香蕉；它用于选择后续要做 AG95 工具偏置与接触测试的候选。

候选必须经过两道碰撞门：首先以完整腕部场景点云运行 GraspNet 的 model-free finger/base/approach
体积碰撞检测；随后在 MuJoCo 中逐控制步检查实际机器人接触。手臂或 AG95 碰桌、碰白盒，或张开
AG95 提前碰香蕉，都会输出 `REJECTED trajectory_collision=...` 并由后续低分候选补位。最终显示的
`candidate_rank` 是通过两道门后的排名；`source_rank` 是它原始分数排名。

通过碰撞门后，候选不再只按 GraspNet 分数排序，而是按“质量 − 末端位姿变化代价”排序：
`utility = quality_weight × 归一化 GraspNet 分数 − translation_weight × (预抓取平移/0.25m) − rotation_weight × (预抓取旋转/π)`。
默认权重为 `1.00 / 0.45 / 0.25`，既保持抓取质量优先，又偏好从当前末端位置移动更短、转动更少的
候选。它是局部预抓取位姿代价，而非 OMPL 的全局最短无碰撞路径；实际轨迹仍必须通过 MuJoCo 碰撞门。
可按任务需求调节，例如更强调少移动：`--translation-weight 0.70 --rotation-weight 0.35`。

同一条 MuJoCo 轨迹碰撞门也用于 `sim_graspnet_pregrasp` 的单候选预抓取/下探。因而候选只要在
张开阶段碰桌、碰白盒、发生上臂/前臂/腕部与 AG95 自碰，或 AG95 提前撞香蕉，脚本会立即报错并停止；
不能进入闭合或抬起。

## 仿真完整抓取、抬起与放置

完整链路为：安全候选 → 定向预抓取 → 下探 → 闭合 → 抬升 → 高空转运 → 白盒内释放 → 垂直撤回。
水果场景现使用供应商网格和显式闭环的六关节 AG95。脚本只有在左右指垫接触均被检测到后才建立
接触验证的运输约束，并且还要求香蕉上升至少 2 cm、仍接近 `gripper_pinch` 才继续。该约束用于
抑制位置驱动刚性四连杆向轻质物体持续注入数值能量；它不是纯接触动力学、力控或 sim-to-real
成功率。终端会明确输出 `mode=CONTACT_VALIDATED_CONSTRAINT`。

`gripper_pinch` 每步同步到两块物理指垫中心。可先检查开、半开、闭合以及内连杆闭环：

```bash
python -m planning.inspect_ag95_physical --hold-seconds 2
MUJOCO_GL=egl python -m planning.test_ag95_physical
```

该窗口和测试均为纯 MuJoCo，不会连接真机。测试会覆盖开度范围内两侧闭环销点重合和指垫平行，
但不替代实物尺寸、TCP、摩擦和力控标定。

```bash
MUJOCO_GL=egl python -m planning.sim_graspnet_pick_place --viewer
```

带 `--viewer` 的执行默认以 `0.5` 倍仿真时间播放，且每次控制更新最多移动末端
`1 cm`，避免动作一闪而过。`--playback-rate 1.0` 为实时，`0.25` 更慢，`0` 则关闭
限速；`--cartesian-step-m 0.005` 可进一步让轨迹更细。无 `--viewer` 的批量验证不会等待。

转运使用 `z=0.90 m` 的两段高空通道，再下降至白盒内 `z=0.76 m` 释放，避免在低位横扫盒壁。
每个候选从干净场景开始；默认按“质量−末端变化代价”排序尝试最多五个，任何碰撞、不可达、抬升
失败或放置失败都会转向下一个候选。`pick_place=SUCCESS` 只表示当前软件流程在该近似模型内完成，
不表示仿真物理抓取可信，更不替代真机 TCP、夹口、力控和 AG95 机构标定。

当前入口严格拒绝直线 IK 插补中任何白盒接触；这不是用来绕过碰撞的执行器。若所有候选在预抓取前
均被拒绝，下一步是接入 OMPL 生成关节空间无碰撞路径（含中间观察/抬升路点），再沿路径逐点复用
相同的 MuJoCo 接触门，而不能删除或放宽碰撞检测。

水果随机化、其他水果、盒子真值到感知的替换、AG95 后续验收以及残差 RL / SmolVLA 推进顺序见
[水果规划交接](../planning/HANDOVER_FRUIT_PLANNING.md)。
