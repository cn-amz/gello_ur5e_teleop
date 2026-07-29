# D435i 标定外参与 MuJoCo 相机坐标追溯

## 结论

腕部 D435i 的 Park 标定结果有效。曾观察到的约 180° 旋转差不是末端法兰定义错误，
而是旧 MuJoCo 相机 site/渲染坐标系与 OpenCV RGB 光学坐标系的固定轴向差异。

UR5e `attachment_site` 是本项目的法兰参考：右手系，`+Z` 从法兰向外。标定录制的
FK 和仿真挂载都使用它，因此不对法兰施加额外旋转。

## 已采用的 Park 外参

`flange_T_d435i_opencv`：

```text
[[ 0.999926042, -0.012135974,  0.000793199, -0.033754607],
 [ 0.012132123,  0.999915393,  0.004692444, -0.086261099],
 [-0.000850080, -0.004682473,  0.999988676,  0.023096297],
 [ 0,            0,            0,            1          ]]
```

其平移为 `[-33.75, -86.26, +23.10] mm`。

## 旧仿真相机约定

旧仿真已被实机视觉验证，其 `d435i_optical_center`/渲染相机坐标系记为 `S`，
OpenCV RGB 光学坐标系记为 `C`。两者共用同一光心，但轴方向不同：

```text
S_T_C = Ry(pi) = diag(-1, 1, -1)
```

也即旧仿真 site 的 X、Z 轴与 OpenCV 光学系相反，Y 轴相同。若直接把
`flange_T_S` 与 `flange_T_C` 相减，会自然得到约 180° 的“旋转 gap”；它只是
坐标命名/渲染约定，而不是相机安装误差。

旧仿真光心的平移是 `[-40, -100, +30] mm`，与 Park 平移相差约
`[+6.25, +13.74, -6.90] mm`（以法兰坐标表示）。

## 当前仿真挂载公式

为保持旧 MuJoCo 相机的图像朝向，同时使其物理光学系对齐标定，代码使用：

```text
flange_T_S = flange_T_C_park * inverse(S_T_C)
```

其中 `S_T_C = Ry(pi)`。随后按 D435i 网格 body 到旧 site 的固定 40 mm 偏移求得
body pose。这样有：

```text
flange_T_S * S_T_C == flange_T_C_park
```

该等式由 `test_aligned_d435i_matches_park_after_legacy_axis_conversion` 自动验证。

## 代码位置

- `teleop/sim_mounts.py`：Park 外参、`S_T_C` 与统一挂载函数。
- `models/realsense_d435i.xml`：旧仿真相机/site 的局部轴约定。
- `teleop/test_ag95_geometry.py`：对齐回归检查。

不要把 `Ry(pi)` 加到 UR5e 法兰、AG95 或真机 TCP；它只属于 D435i 的旧 MuJoCo
渲染 site 与 OpenCV 光学系之间的坐标转换。
