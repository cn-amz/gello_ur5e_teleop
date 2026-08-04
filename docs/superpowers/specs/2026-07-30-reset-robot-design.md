# 真机复位脚本设计

## 目标

为每条真机采集轨迹提供独立的、可重复的初始状态：UR5e 以受控 `moveJ` 回到
`teleop.gello_teleop.UR5E_HOME`，到位后将 DH AG-100/AG95 夹爪张开。

目标关节角固定为 `[-90°, -90°, -90°, -90°, +90°, 0°]`。该常量与 GELLO
关节映射配对，脚本不得复制或另行定义它。

## 范围与接口

新增模块入口：

```bash
python -m teleop.real.reset_robot              # 默认预览，不运动
python -m teleop.real.reset_robot --execute    # 回 HOME 后张开夹爪
```

参数：

- `--execute`：唯一允许真实运动的开关；缺失时只连接、读取、打印复位计划。
- `--robot-ip`：覆盖默认 UR5e 地址。
- `--speed`、`--acceleration`：覆盖 `MOVEJ_SPEED` 与 `MOVEJ_ACCELERATION`。
- `--settle`：夹爪张开后的最大等待时间。

脚本不连接 GELLO，不启动 MuJoCo 查看器，不修改标定数据，也不承担遥操录制。

## 执行流程

1. 读取并打印当前六轴实测角、目标角、最大关节变化量以及夹爪目标位置 `1000`。
2. 没有 `--execute` 时退出成功，且绝不创建 RTDE 控制接口或向夹爪写寄存器。
3. 有 `--execute` 时，通过既有 `UR5eRTDE.connect()` 门禁确认真机处于
   `RUNNING`、`NORMAL`、Remote Control 状态。
4. 调用既有 `move_joints(UR5E_HOME, speed, acceleration)`，等待运动完成；不得用
   `servoJ`，不得绕过现有的真实关节约定转换。
5. 仅在 `moveJ` 返回成功后连接夹爪，以同步寄存器写 `write_position_now(1000)`
   发送完全张开位置；不能只调用 `set_position()`，因为独立脚本不运行夹爪后台
   写线程。随后轮询位置/状态直到到位或 `--settle` 超时。
6. 无论成功、异常或 `Ctrl+C`，均释放夹爪连接与 RTDE 控制脚本；机械臂移动失败时不
   操作夹爪，并以非零退出码报告。

## 安全约束

- `--execute` 是显式确认；默认命令可安全用于检查复位目标。
- `moveJ` 使用项目现有保守默认值 `0.4 rad/s`、`0.8 rad/s²`。
- 夹爪只在机械臂已完成 HOME 后张开，避免携物回程中提前释放。
- 复位脚本不会关闭急停、清除保护停机或绕过 UR5e 的硬件安全限制。
- 采集前仍需运行 `python -m teleop.real.check_hardware`；脚本不是硬件体检的替代品。

## 测试与文档

离线测试通过可注入的假 RTDE/夹爪对象验证：默认预览零运动、`moveJ` 使用 HOME
常量、夹爪只在成功回 HOME 后张开、失败时不张开、资源始终释放。真机采集快速指南
增加每条轨迹的“复位 → 双相机 dry-run → 录制”顺序与命令。
