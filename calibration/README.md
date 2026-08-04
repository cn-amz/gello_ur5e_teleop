# UR5e 双相机标定流程

本项目不做普通 stereo calibration：腕部 D435i 随 UR5e 运动，外置相机固定，二者的相对外参会随姿态变化。因此需要分别完成两次离线 checkerboard 标定。采集脚本只读取相机和机器人实测状态；保存样本本身不会向机械臂发送运动命令。

## 标定板与采集原则

使用固定规格的棋盘格：**12×9 个方格，即 11×8 个内角点，方格边长 10 mm**。板子外沿约 **150 mm** 只是选择和摆放标定板时的物理尺寸信息，**不是**传给求解器的数值。

每个会话至少保存 **15 组**合格样本，并让法兰覆盖宽范围平移和旋转（旋转跨度至少 20°）。图像必须能看清完整棋盘格，板和相机安装在同一会话中不得松动或移动。运行采集程序后：

- 在启动脚本的控制终端输入 `s` 并回车：保存一组原始 PNG 与机器人状态；成功时会打印 PNG/样本编号。
- 在控制终端输入 `q` 并回车：安全退出采集。
- 独立预览窗口会显示棋盘格识别状态，但采集不因识别失败而拒绝保存。求解器离线读取 PNG，检测 11×8 内角点并丢弃无效图像。

## 1. 腕部 D435i：眼在手上

将棋盘格**固定在工作区**，让安装在法兰上的 D435i 随机械臂从至少 15 个宽旋转姿态观察该板。结果中的 `flange_T_d435i` 描述 D435i 相对 UR5e 法兰的安装外参。求解器只使用保存的关节角进行 UR5e 法兰正解，示教器 TCP 工具偏移不参与计算。

```bash
conda activate smolvla_ur5e
cd ~/CodeSpcae/gello_teleop
python calibration/capture_calibration.py --mode eye-in-hand --camera d435i --output calibration/wrist_20260728
python -m calibration.solve_calibration calibration/wrist_20260728
```

## 2. 外置相机：眼在手外

将棋盘格**刚性固定在法兰**，保持外置相机固定不动，再让法兰带着板子从至少 15 个宽旋转姿态被外置相机观察。结果中的 `base_T_external_camera` 描述外置相机相对机器人基座的外参；每种方法还会记录估计出的 `flange_T_board` 及逐样本一致性残差。

标定采集默认**不连接夹爪控制**，因此不会把 GELLO J6 映射为开合命令；已夹住的标定板会保持原状。只有确实需要由 GELLO 控制夹爪时才额外传入 `--use-gripper`，眼在手外标定不应使用该选项。

若用真机夹爪夹持标定板，先将板放在两指之间，然后先预览参数（不会打开串口或移动夹爪）：

```bash
python calibration/hold_calibration_board.py --position 0 --force 20 --speed 10
```

确认位置无误后，显式执行低力低速闭合：

```bash
python calibration/hold_calibration_board.py --execute --position 0 --force 20 --speed 10
```

输出 `grip_status=2` 表示夹住物体；若夹力不足，逐步将 `--force` 增至 `30`、`40`。未初始化时脚本默认拒绝动作；只有在**移开标定板且手指净空**后，才使用 `--initialize`。

采集完成后，先用手托住标定板，随后张开夹爪释放它：

```bash
python calibration/hold_calibration_board.py --execute --open --speed 10
```

DH 夹爪中 `0=闭合`、`1000=张开`；`--open` 等价于 `--position 1000`。

```bash
conda activate smolvla_ur5e
cd ~/CodeSpcae/gello_teleop
python calibration/capture_calibration.py --mode eye-to-hand --camera external --output calibration/external_20260728
python -m calibration.solve_calibration calibration/external_20260728
```

可把结果写到指定位置：

```bash
python -m calibration.solve_calibration calibration/external_20260728 --output calibration/external_20260728/result.json
```

求解器只处理已经写入磁盘的会话，不连接机器人或相机。样本不足、法兰旋转跨度不足或 OpenCV 解退化时会返回非零退出码，不会生成可用结果。

## `calibration_result.json`

默认结果文件是会话目录内的 `calibration_result.json`。其主要字段为：

- `camera_matrix`、`distortion`、`image_size`：本次会话拟合的相机内参。
- `rms_reprojection_error`、`per_image_reprojection_errors`：棋盘格重投影误差（像素）。
- `sample_count`、`input_session`、`diversity`：输入会话及采样范围证据。
- `result_transform`：腕部会话为 `flange_T_d435i`，外置会话为 `base_T_external_camera`。
- `methods.park` 与 `methods.horaud`：各自的正向/逆向 4×4 变换矩阵；外置会话还含 `flange_T_board` 和逐样本 `residuals`。
- `method_disagreement`：Park 与 Horaud 的平移差（米）和旋转差（度）。命令行也会将平移差显示为 mm。

优先检查两种方法是否接近，并结合重投影误差和外置相机的逐样本残差判断。若方法差异明显，先补拍更分散的姿态，再检查棋盘格和相机/TCP 固定是否松动；不要直接采用不一致的结果。
