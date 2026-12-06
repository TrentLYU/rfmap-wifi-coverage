# Phase 2 — RSSI 插值预览（IDW）

> 日期：2026-12-04
> 目标：把「户型图 + AP + 实测点」变成有物理坐标和 dBm 色标的热力图，作为 U-Net 之前的
> baseline 与可视化/坐标核对工具。**不是模型预测。**

![插值预览](assets/phase2_heatmap_room1.png)

## 1. 新增内容

### 后端

| 文件 | 作用 |
|---|---|
| `backend/app/rooms.py` | 房间几何（户型1 矩形、户型2 多边形）、户型图像素↔米标定 |
| `backend/app/interpolation.py` | room mask 栅格化 + IDW 网格 |
| `backend/app/main.py` | 新增 `/api/rooms`、`.../points`、`.../preview` |

### 前端

| 文件 | 作用 |
|---|---|
| `frontend/src/components/HeatmapPreview.vue` | 画布渲染：户型图、热力网格、AP、实测点、坐标轴、镜像开关 |
| `frontend/src/App.vue` | 新增「06 / HEATMAP PREVIEW」面板 |
| `frontend/src/style.css` | 预览面板样式 |

### 测试

`tests/test_phase2_preview.py`：房间几何、户型图标定、IDW 精确点/掩膜/参数校验。

## 2. 接口

```text
GET /api/rooms
GET /api/projects/{project_id}/measurements/{measurement_id}/points
GET /api/projects/{project_id}/measurements/{measurement_id}/preview
      ?room=room1|room2       默认 room1
      &cell_size=0.1          0.02–1.0 m
      &power=4                IDW 幂 0.5–6.0
```

`preview` 返回：

- `grid`：`nx`/`ny`/`cell_size_m`/`values`（二维，房间外为 `null`）/`mask`
- `room`：`width_m`/`depth_m`/`outline`/`x_from_right`
- `image`：户型图 URL + 像素标定 `inner`（左/上/右/下像素）
- `points`、`measurement.ap`、`color_scale`、`stats`
- `is_model_prediction: false`、`disclaimer`

## 3. 坐标与标定

### 户型1

- 内墙净尺寸：`12.643 m × 11.737 m`；外墙 `13.123 m × 12.357 m`。
- **X：自右墙（东）起算，向左递增**。依据：用户说明“原点在右下角”；AP (0.9, 6) 距右墙
  0.9 m；4 个缺失点在 x=11.9 贴着左墙的黑色凸出物。**仍需用户最终确认。**
- **Y：自南墙起算，向北递增**；`Y=12` 比房间宽（Y 方向）11.737 m 多 0.263 m，按“名义网格、最后一行贴北墙”
  显示在墙内，不裁剪、不改值。
- 户型图标定：自动识别灰色室内矩形，得到像素框 `(228, 204)-(1519, 1402)`，
  `≈102.1 px/m`，宽高比误差 <1%。识别失败时前端只画几何、不叠加图片。

### 户型2

- L 形多边形 8 顶点，面积 `18.705 m²`；X 自西墙起算。
- 无户型图（项目未上传），只画多边形与热力图。
- 5 个网格位置在房间外（均为未测），生成 mask 时自动排除。

### 镜像开关

页面上的「X 轴镜像」只影响 X 与户型图的左右对应关系，不改数据、不改接口。
默认按各房间的 `x_from_right`；勾选后翻转。可用来快速核对到底哪种方向与户型图一致。

## 4. 插值方法

- 反距离加权（IDW），默认幂 4、网格 0.1 m；可选 0.2/0.1/0.05 m 与幂 2/3/4。
- 只在 room mask 内计算与显示；房间外为 `null`，前端透明。
- 幂 4 比幂 2 更能保留 AP 附近的局部峰值（幂 2 会被远处点拉平约 5–10 dB）。
- 色标按当前批次数据范围动态 ±1 dB，图例显示实际上下限。
- 该方法只用于检查坐标/AP/数据分布，**不能作为精度结论**。

## 5. 验证

```powershell
backend\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- Phase 1 数据测试 18 项 + Phase 2 测试 9 项，全部通过。
- `preview` 接口实测：room1 / 0.1 m → 127×118 网格，14,742 个有效单元，约 126 KB，耗时 <0.1 s。
- 页面截图见 `docs/assets/phase2_heatmap_room1.png`、`docs/assets/phase2_heatmap_room2.png`。

## 6. 已知限制与下一步

- 户型1 的 X 方向、`Y=12` 基准、批次2/3 的 AP 仍待用户确认。
- 家具尚未进入预览；Phase 3 可作为额外输入通道。
- 预览使用数据库中的批次点；刷新后可重新选择批次（不再依赖导入响应）。
- 下一步：Phase 3 仿真场景生成 + mask-aware U-Net；需要先安装 PyTorch（CPU 版）。
