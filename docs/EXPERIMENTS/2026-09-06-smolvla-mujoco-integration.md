# SmolVLA → MuJoCo 接入记录

日期：2026-09-06  
目标：把已导出的 SmolVLA ONNX 推理、50 Hz action scheduler 和 7D 数据契约接入现有水果 MuJoCo 场景，
同时不改变既有 RTDE 真机启动路径。

## 已完成

- 新增 `--backend sim`。该路径不导入 RTDE、D435i/UVC 或夹爪串口；`--execute` 与它互斥。
- 使用现有 `PickPlaceEnv(control_mode="smolvla_joint")`：cam1 为 `d435i_rgb_camera`，cam2 为
  `external_rgb_camera`，均为 640×480 RGB；状态/动作均为 `[q0..q5, gripper_closedness]`。
- 复用原有 `AutonomyController`、ONNX inference worker、latest-only IPC、RTC action chunk scheduler、
  runtime package 和 JSONL audit。仿真审计模式标为 `simulation`。
- 新增独立配置 `smolvla_edge_deploy/configs/smolvla_simulation_2hz.yaml`，不再为试验修改真机的
  `smolvla_autonomy_2hz.yaml`。
- 新增仿真操作指南，并从原 `SMOLVLA_AUTONOMY_RUNBOOK.md` 与 docs 索引链接到该页。

## 本次验证

| 检查 | 结果 | 证据 |
|---|---|---|
| 仿真适配器离线契约 | 通过 | `python -m smolvla_edge_deploy.edge.test_simulation` → `Simulation adapters: PASS` |
| 既有 autonomy CLI / controller 回归 | 通过 | `test_autonomy_cli`、`test_controller` 均通过 |
| MuJoCo 真实场景 smoke | 通过 | `PickPlaceEnv.reset(seed=0)` 得到 7D state，腕部/外置 RGB 均为 `(480, 640, 3)`，执行一帧合法 7D action 成功 |
| CUDA 动态库路径 | 已定位 | 必须在启动 `edge.runtime` 前 export CUDA 13/cuDNN 9 路径；YAML 只足以配置后续 spawn 的 worker |
| ONNX CUDA 自检 | 当前环境阻塞 | provider 已加载到 CUDA 调用阶段，但返回 `CUDA failure 100: no CUDA-capable device is detected`，因此按 fail-closed 规则退出 |

根因已进一步定位为**本 Agent 执行会话的设备隔离**：该会话能读取到 PCIe 与内核模块信息，但它自己的
`/dev` 只暴露了 `/dev/nvidia-caps`，不存在 `/dev/nvidia0`、`/dev/nvidiactl` 或 `/dev/nvidia-uvm`，因此
本会话的 `nvidia-smi` 和 CUDA Driver API 均不能使用 GPU。用户已确认其正常终端的 `nvidia-smi` 可用，
故不能把这里的结果归因为宿主机驱动故障，也不应在此会话中重装驱动或创建设备节点。不能将此记录写成完整
ONNX 闭环通过；应在用户的正常 GPU 终端按仿真 Runbook 第 3 节重跑。

## 下一步与验收

1. 在目标 GPU 主机激活 `smolvla_ur5e`、设置 `MUJOCO_GL=egl` 和 CUDA/cuDNN `LD_LIBRARY_PATH`，运行
   `edge.runtime --config smolvla_simulation_2hz.yaml`；仅当出现 `warmup done` 与 `self_test PASS` 后继续。
2. 用 `--backend sim --sim-seed 0` 完成 60 秒闭环，检查审计中的 `mode=simulation`、7D `input_state`、
   7D `dispatch.raw_action`、RTC 字段和终止原因。
3. 固定 seed 先建立基线，再用 `--sim-domain-randomization` 分组评估。每次保存模型路径、revision、seed、
   随机化开关、成功/失败标签和审计目录。
4. 只有仿真集成验收后，才回到原真机 Runbook 第 1 节；仿真没有替代 RTDE health、真实 TCP floor veto、
   DH 夹爪反馈或现场人工安全门控。
