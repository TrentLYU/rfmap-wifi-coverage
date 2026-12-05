# Phase 2b — 任意户型图的房间标定

> 日期：2026-12-04
> 目标：不再把户型写死在代码里。任何一张有尺寸标注的户型图，都可以在网页上标定后
> 生成同尺寸的热力图。

![房间标定面板](assets/phase2b_calibration.png)

## 1. 用户流程

1. 新建项目；
2. 上传户型图（PNG/JPG/WEBP）；
3. 在「房间与坐标标定」面板填写图上标注的**长、宽**（米，长 = 左右，宽 = 上下）；
4. 选择 X 轴方向：自右墙起算（原点右下角）或自左墙起算（原点左下角）；
5. 点「在户型图上框选房间」，在图上依次点击房间的**两个对角内角**（左上、右下）；
6. 保存标定；
7. 导入 RSSI CSV（`x_m,y_m,rssi_dbm`），AP 坐标按同一坐标系填写；
8. 下方「RSSI 插值预览」按项目标定生成热力图，并叠加到框选的区域上。

## 2. 数据模型

`projects` 表新增 `room_config_json`：

```json
{
  "width_m": 10.0,
  "depth_m": 8.0,
  "x_from_right": false,
  "outline": null,
  "image_box": {"left": 228, "top": 204, "right": 1519, "bottom": 1402},
  "updated_at": "2026-12-04T14:19:56Z"
}
```

- `width_m`（长，X 方向）/ `depth_m`（宽，Y 方向）：墙内净尺寸，不含墙厚；
- `x_from_right`：X 轴从右墙（`true`）还是左墙（`false`）起算；Y 轴始终从南墙（下方）起算；
- `image_box`：户型图上房间内角的像素框；框内区域线性映射到 `[0, width] × [0, depth]`；
- `outline`：可选多边形顶点（米），用于 L 形/不规则房间；为 `null` 时使用矩形。

## 3. 接口

```text
GET /api/projects/{id}/room     -> {configured, config}
PUT /api/projects/{id}/room     <- {width_m, depth_m, x_from_right, image_box?, outline?}
```

`preview` 接口行为：

- 有项目标定 → 使用标定（`configured: true`，`room.id = "custom"`），忽略 `room` 参数；
- 无标定 → 回退到内置户型1，保持旧页面可用；
- 有 `image_box` → 底图按框叠加；无框 → 只画几何网格，不叠加图片。

## 4. 校验与容错

- 长、宽必须在 0.5–100 m；
- 图片框必须落在图片范围内、宽高至少 20 px；
- 多边形至少 3 个顶点且不能自相交；
- 未标定的旧项目不会失效：预览仍用内置户型1；
- 标定保存后前端自动重载预览。

## 5. 代码

| 文件 | 变更 |
|---|---|
| `backend/app/rooms.py` | `room_from_config`、`validate_image_box`、`calibration_from_box`、`is_simple_polygon` |
| `backend/app/main.py` | `projects.room_config_json` 迁移、GET/PUT `/room`、预览优先使用项目标定 |
| `frontend/src/components/RoomCalibration.vue` | 标定面板（长宽/方向/框选/保存） |
| `frontend/src/components/HeatmapPreview.vue` | 去掉写死的房间下拉，使用项目标定 |
| `frontend/src/App.vue` | 新增 06 标定面板，预览改为 07 |
| `tests/test_phase2_preview.py` | 自定义房间、多边形、非法尺寸、图片框、标定换算 |

## 6. 限制

- 目前只支持**轴对齐**的房间（图片不旋转）；斜置户型需要后续支持旋转角。
- 不规则房间的 `outline` 接口已支持，但界面暂未提供“点顶点”的交互，需要先用矩形近似。
- 标定是“图片像素 → 米”的线性映射；如果图片本身不是等比缩放，热力图会随之变形。
- 热力图仍是 IDW 插值，不是 U-Net 预测。
