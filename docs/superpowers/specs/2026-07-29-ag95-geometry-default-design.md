# AG95 几何默认安装设计

## 目标

提供一个不影响现有 2F-85 遥操的 MuJoCo AG95 可视化场景。它用于检查
UR5e 法兰、AG95 本体、D435i 光心之间的几何关系，并报告 AG95 夹持中心到
法兰参考点的距离。

## 安装约定

- `attachment_site` 是 UR5e 的法兰参考点。
- `ag95_base_link` 以单位刚体变换固定到 `wrist_3_link`，即几何默认安装：
  `flange_T_ag95_base = I`。
- 这不是从真实安装反推得到的变换，也不使用示教器中当前的
  `flange_T_tcp.z = 287.06 mm` 作为 AG95 尺寸。
- AG95 几何来自工作站现有的 DH Robotics AG95 URDF；其可视网格随本项目
  复制，避免依赖缺失的 ROS 工作区源目录。

## 组成

1. `models/ag95.xml`：以 URDF 的静态张开关节姿态组织 AG95 视觉网格，定义
   `ag95_base_link` 和两个指尖中心参考点。
2. `scenes/scene_ur5e_ag95_d435i.xml`：包含 UR5e、AG95、D435i 和现有地面。
3. `teleop/view_ag95_geometry.py`：加载场景，设置与 `gello_teleop.py` 相同的
   `UR5E_HOME`，把 AG95 本体按上述单位变换挂到法兰，显示 site 坐标轴，并在
   终端打印 `attachment_site_T_ag95_pinch` 和欧氏距离。
4. `teleop/ag95_geometry.py`：纯函数保存安装变换和夹持点计算，供查看器和测试
   共用。
5. `docs/OPERATION.md`：在原来的纯仿真 GELLO 遥操命令旁增加 AG95 几何检查命令，
   明确它不连接真机、不执行 GELLO 遥操、也不代表已完成真实夹爪安装标定。

## 数据与坐标

`ag95_pinch` 是两个指尖参考点的中点。其距离由 MuJoCo 运行时前向运动学计算，
不会硬编码为 287 mm。查看器打印的平移使用 `attachment_site` 坐标系表达，
便于与之后获得的真实 `flange_T_ag95_base` 直接对比。

## 错误处理与边界

- 缺失 site 或模型定义时，查看器以清晰异常终止，不连接任何硬件。
- AG95 本阶段是几何检视模型；它不接入 DH 夹爪总线，不替换 2F-85 的控制器，
  也不把结果写回真机 TCP。
- 当获得真实 AG95 的法兰安装变换后，只替换集中定义的安装常量，再次运行同一
  查看器即可复核。

## 验收

- MuJoCo 能加载 AG95 场景。
- `UR5E_HOME` 下，查看器能计算并打印法兰到 `ag95_pinch` 的非零距离。
- 单元测试验证单位安装变换与中点计算。
- 操作文档包含可复制的启动命令和坐标/用途边界。
