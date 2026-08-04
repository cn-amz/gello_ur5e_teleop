# SmolVLA 自主执行：边缘端 dry-run 实验记录

日期：2026-08-04  
任务：固定场景“香蕉 → 白纸”  
结论：推理、双相机、RTDE receive、50 Hz 调度与安全过滤完成 60 秒 dry-run；尚未进行真机运动。

## 配置

| 项目 | 值 |
|---|---|
| Python 环境 | `smolvla_ur5e` |
| 推理设备 | NVIDIA RTX 4060，ONNX Runtime `CUDAExecutionProvider` |
| 模型 | `chunk_size=50`，`action_dim=7`，`fps=50` |
| 观测 | cam1：腕部 D435i RGB；cam2：LRCP P1080P 外置 RGB |
| 图像 | 双相机均为 640×480 @ 30 FPS |
| 机器人 | UR5e `192.168.1.10:30004`，SN `20225501648`，PolyScope 5.12.2 |
| 控制周期 | 50 Hz（20 ms） |
| 任务输出 | 6 个关节目标（rad）+ 夹爪闭合度 |

权重目录为本地 `smolvla_edge_deploy/onnx/`，未提交至 Git。

## 预检结果

| 检查 | 结果 |
|---|---|
| D435i 单独采集 | 640×480 @ 30 FPS，连续收到 60 帧 |
| 外置 RGB 单独采集 | 5 秒收到 139 帧，最大帧间隔 38.1 ms |
| 双相机并发采集 | D435i 144 帧、外置 RGB 139 帧，最大间隔分别 36.7 / 39.4 ms |
| CUDA worker + 双相机 | 两台相机均保持新鲜帧，未观察到 CUDA 阻塞采集 |
| ONNX 数值自检 | `max|chunk-ref| = 2.21e-04 < 0.02`，通过 |

RTDE receive 建连会短暂阻塞外置相机 Python 回调，实测建连约 1.295 秒，刚建连后的 cam2 帧龄
约 1289.8 ms；两秒后恢复到约 21.8 ms。控制器因此在启动阶段增加了最长 2 秒的双相机新鲜帧
等待门控，且在此之前不 arm、不启动 watchdog、不下发动作。

## 60 秒 dry-run

运行命令：

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --models /home/kaly-guo/CodeSpcae/gello_teleop/smolvla_edge_deploy/onnx
```

审计记录最终事件：

```json
{"event":"stop", "mode":"dry_run", "reason":"runtime_timeout", "would_send":true}
```

本次运行未以 `sensor_not_ready`、`inference_timeout`、`backend_rejected` 或
`controller_error` 结束。所有 dispatch 审计记录为 `backend_ok: true`、
`would_send: true`、`gripper_applied: false`，确认 dry-run 未对夹爪或机械臂下发真实控制。

实测单块推理端到端延迟为约 220–241 ms，低于 300 ms 终止阈值。动作块包含 50 个 20 ms 点；
由于推理完成时前 11–12 点已经过时，调度器跳过它们，在下一新块到来前通常消费约 10 个及时点，
再用最新块覆盖旧计划。这是 latest-wins 的实时分块、闭环重规划方式，而非完整执行 1 秒开环块。

## 已知提示与限制

- ONNX Runtime 输出过 `ScatterND` 和 `Conv fallback` 警告；CUDA provider 已选中，且数值自检通过。
- dry-run 验证的是传感、推理、调度和安全逻辑，不能替代真实抓取成功率或碰撞安全证明。
- 真机执行前仍需按照 [操作指南](../SMOLVLA_AUTONOMY_RUNBOOK.md) 完成人工场景与急停检查。
