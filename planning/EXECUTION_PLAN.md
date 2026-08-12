# 水果抓取：感知—执行—残差学习执行计划

## 已确定的边界

- 任务是右侧 A4 随机区域中的香蕉，放入左侧白色 A4 目标盒。
- 视觉只使用两路 RGB：腕部相机和固定外置相机；不将深度作为训练或部署依赖。
- 机器人状态、规划参考、SmolVLA 动作和残差动作统一为 7 维：
  `[q0, q1, q2, q3, q4, q5, gripper_closedness]`。
- `q_ref` 是绝对关节目标；RL 只输出有界 `delta_q`，由
  `smolvla_contract.add_bounded_residual()` 合成为最终 7 维动作。
- 任何真机动作只允许通过 `RealBackend.step()` 与 `SafetyFilter`；不得直接调用
  `servoJ`。

## 共享层（先实现）

在 `planning/` 中新增以下可被四个入口共用的轻量模块，避免仿真和真机各自定义数据格式：

| 模块 | 责任 | 主要输入/输出 |
| --- | --- | --- |
| `perception.py` | 双 RGB 同步、香蕉与白盒的检测/分割、跨视角三角化或置信度融合 | 两帧 RGB + 标定 + 7D 关节状态 → `TaskPerception` |
| `task_state.py` | 定义 `TaskPerception`、任务阶段、置信度与丢失目标状态 | 不包含 MuJoCo 真值 |
| `planner.py` | 将感知任务状态变为抓取/放置参考动作 | `TaskPerception` + 当前状态 → 7D `q_ref` |
| `metrics.py` | 成功、碰撞、超时、感知误差、动作与安全过滤统计 | rollout → 统一指标 |
| `recording_adapter.py` | 用 `SessionRecorder` 写入统一 episode 字段 | 观测、参考、残差、最终动作、事件 |

`smolvla_contract.py` 保持为唯一的 7D 数值契约。感知输出的是物体/盒子位姿、掩码和置信度，
不是仿真中的 `object_qpos`；后者仅用于仿真奖励、监督标签和评估。

## 四个可运行入口

### 1. `sim_perception_execution.py`

目标：单个 MuJoCo 水果场景中的双 RGB 感知闭环执行。

1. 从 `PickPlaceEnv` 取得腕部 RGB、外置 RGB 与当前 7D 机器人状态。
2. `perception.py` 输出香蕉位姿/掩码/置信度和目标盒位姿/置信度。
3. `planner.py` 的状态机输出 7D `q_ref`，再由 `PickPlaceEnv.step_residual(q_ref, zeros)` 执行。
4. 记录成功率、规划误差、感知误差与失败原因；MuJoCo 真值只在评估中比对。

验收：不用 object 真值作为控制输入时，能完成单香蕉抓取放置并输出可复现实验日志。

### 2. `sim_vectorized_perception_rl.py`

目标：多个并行 MuJoCo 环境中训练 7D 关节残差策略。

1. 封装 vectorized 环境；每个环境都复用上面的感知、规划和 7D 契约。
2. 首阶段用 oracle 感知验证残差学习；随后切换为 perception-in-loop，量化视觉误差带来的退化。
3. 域随机化覆盖：香蕉初始位姿、光照、背景/纹理、RGB 噪声、相机小外参扰动、摩擦、质量。
4. 策略输入含双 RGB 感知结果、当前 7D 状态、`q_ref` 和任务阶段；输出受限 7D `delta_q`。
5. 记录每步 `rgb_wrist`、`rgb_external`、感知结果、`q_ref`、raw/clip 后残差、最终动作、奖励、接触和成功事件。

验收：相对零残差基线，在随机化验证集上提高成功率，且残差限幅、关节限制与 episode 日志均通过测试。

### 3. `real_perception_execution.py`

目标：同一感知—规划闭环在真机安全执行，并可录制数据。

1. 复用 `LatestCameraPair` 获取双 RGB，复用相机标定和 `RealBackend` 获取实测关节状态。
2. 复用 `perception.py` 与 `planner.py`；参考动作提供器保留可插拔接口：先用传统规划，后可切换到已遥操微调的 SmolVLA 推理输出。
3. 依次支持 `--dry-run`（只显示感知、参考与安全审计）和 `--execute`（发送过滤后的动作）。
4. 增加 `--record-dir`、`--task` 和录制开关，通过 `recording_adapter.py` / `SessionRecorder` 保存双 RGB、实测状态、规划参考、请求动作、最终安全动作与事件。

验收：dry-run 连续运行无陈旧帧/时间不同步告警；execute 时所有动作都有 `SafetyFilter` 审计记录，录制可被现有 LeRobot 转换器读取。

### 4. `real_residual_rl.py`

目标：在严格保护下执行残差策略，并为保守的真机残差学习收集/使用数据。

1. 输入与真机感知执行完全一致；`q_ref` 来自规划器或 SmolVLA，残差策略仅输出小范围 `delta_q`。
2. 初始策略固定为零残差；先采集真实 rollout，再离线/批量更新策略，先 dry-run，最后小批量受监督真机验证。
3. 禁止无约束在线 PPO；每一步仍经过残差限幅、关节限制和 `SafetyFilter`，过滤/拒绝时立即 hold 或退出 episode。
4. 同样接入 `SessionRecorder`，额外记录 raw 残差、裁剪残差、参考动作、过滤后最终动作、奖励/人工标签和安全事件。

验收：零残差、离线策略和候选策略均可回放比较；候选策略必须先通过仿真、dry-run 和安全审计，才允许有限次数的真机 episode。

## SmolVLA 与遥操作的接入顺序

1. 用已有遥操作微调 checkpoint 作为后续 SmolVLA 起点；此处只定义推理输入/输出接口，不依赖服务器训练代码。
2. 将 `teleop/gello_teleop.py` 已有的 `prepare_recording()`、`_start_camera_streams()`、`_record_tick()` 封装进 `recording_adapter.py`，供两个真机入口共同调用，避免重复录制逻辑。
3. 录制 schema 以现有 LeRobot 导出字段为基础，新增 `q_ref`、`delta_q_raw`、`delta_q_clipped`、`safe_action`、`perception` 与 `task_phase`；所有动作字段均为明确的 7D float32。
4. `InferenceWorker` 仍只负责 SmolVLA 推理；控制进程负责相机时间同步、感知、规划、残差合成、记录与安全执行。

## 实施和验收顺序

1. 共享层 + 单场景 oracle 感知闭环。
2. 单场景 perception-in-loop（双 RGB）并固化指标。
3. 多环境随机化 + 仿真残差 RL。
4. 真机 dry-run + 双 RGB 录制。
5. 真机规划/SmolVLA 执行录制。
6. 离线残差学习、仿真回归、真机 dry-run、保守小批量真机残差验证。

每一阶段结束前保留单元测试、回放日志和固定随机种子评估；未通过前不推进到下一阶段。
