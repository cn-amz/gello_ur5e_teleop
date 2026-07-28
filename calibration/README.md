# UR5e 双相机标定流程

本项目不做普通 stereo calibration：腕部 D435i 随 UR5e 运动，外置相机固定，二者的相对外参会随姿态变化。借鉴 `calibrate_single_web/backend` 的质量控制思路（逐帧目标检测、同步机器人位姿、姿态多样性与多算法 hand-eye 对比），采用两次独立标定。

1. 腕部相机手眼：把 Charuco 板固定在工作区；遥操作使 D435i 从至少 15 个、旋转跨度超过 20° 的位姿观察它。输出 `T_tcp_from_d435i`。
2. 外置相机眼在手外：把同一板刚性固定在 TCP；移动机械臂使外置相机从至少 15 个多样姿态观察它。输出 `T_base_from_external`。

脚本只使用 RTDEReceiveInterface 与相机读取，不发任何运动命令。每次在机械臂静止时按空格记录一组“图像 + 实测 TCP 位姿”；回车求解；ESC 丢弃。

```bash
conda activate smolvla_ur5e
cd ~/CodeSpcae/gello_teleop
python calibration/robot_camera_handeye.py wrist \
  --output calibration/wrist_handeye.json
python calibration/robot_camera_handeye.py external \
  --output calibration/external_handeye.json
```

每份 JSON 都保存 Tsai、Park、Horaud、Andreff、Daniilidis 五种算法的结果，以及方法间平移差和姿态多样性。优先使用 `park`；若五种结果相差超过约 5 mm，应补拍更分散的位姿或排查板子是否松动。
