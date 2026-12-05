# Phase 4：把 U-Net 接到网站（可选模式）

> 日期：2026-12-06
> 状态：已上线到本机网站 `http://127.0.0.1:5173`，后端 `http://127.0.0.1:8000`
> 默认仍是 IDW；U-Net 是明确标注的**实验模式**

---

## 1. 做了什么

- 后端新增 `backend/app/model_service.py`：加载 `training/runs/v2_fusion/best_model.pth`，构建 9 通道输入并推理；
- `/api/projects/{project_id}/measurements/{measurement_id}/preview` 增加 `model` 参数：
  - `model=idw`（默认）：原来的 IDW；
  - `model=unet`：U-Net v2 实验预测；
- 前端 `HeatmapPreview.vue` 增加“预测方式”下拉：
  - `IDW 插值（默认）`
  - `U-Net 实验（跨房间未验证）`
- 支持深链：`http://127.0.0.1:5173/?model=unet`；
- 图例/标题/说明会随模式切换：
  - U-Net 模式显示“U-Net 实验预测”“跨房间/换 AP 未验证”；
  - 显示本次输入点数（最多 8 个）。

## 2. 模型与输入

| 项 | 值 |
|---|---|
| 模型 | v2_fusion（9 通道，物理底图 + 残差） |
| 权重 | `training/runs/v2_fusion/best_model.pth` |
| SHA-256 | `001772278c728c2e54d1ecf3af36aa14c4571f6d1bc71e2446d7bcd78b0d3eae` |
| 训练数据 | 1000 个合成场景，矩形+L 形，3–8 点 |
| 输入点 | 从当前批次中选**最多 8 个**（最远点采样），匹配训练预算 |
| IDW 输入 | 当前批次**全部**实测点 |

9 通道：`room_mask, boundary, ap_map, distance, sparse, measurement_mask, furniture, idw_prefill, physical_base`。

坐标：后端把 room1 的 `x_from_right` 点/AP 转到画布坐标，推理后再翻转回预览坐标；户型2 恒等。

## 3. 运行方式

后端（torch 不在 backend venv，`model_service` 会临时把宿主 Python 3.14 的 site-packages 加入 `sys.path`）：

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

前端（Vite）：

```powershell
cd frontend
npm run dev
```

首次 U-Net 请求会加载 torch/权重，约 **2 s**；之后单次推理约 **0.1–0.3 s**。

## 4. 验证

- 后端 33 项测试通过；
- 前端 `vue-tsc --noEmit` 通过；
- 接口实测：

```text
GET .../preview?model=unet&cell_size=0.2
is_model_prediction=true
method=unet_v2_feature_fusion
model_input.used=8, max=8
grid=64x59
```

- 页面实测：`?model=unet` 显示 U-Net 模式、8/8 输入点、实验提示。

## 5. 必须说明的限制

1. **U-Net 在 room1 的零样本 MAE 仍不如 IDW**（v2 3.38–4.67 vs IDW 2.81–3.07，K=3/5/8）；
2. 只在合成 + L 形、3–8 点数据上训练；**跨房间/换 AP 未验证**；
3. 网页默认 IDW，U-Net 只作实验对照；
4. 当前页面使用“整批实测点”中的最多 8 个；真实产品应让用户只输入 3–8 个点；
5. 后端依赖宿主 Python 的 torch；若换机器，需要在 backend venv 安装 torch，或重新指向宿主 site-packages；
6. 权重文件在项目 `training/runs/v2_fusion/`，不在 backend 目录内。

## 6. 改动的文件

- `backend/app/model_service.py`（新增）
- `backend/app/main.py`（preview 增加 `model` 分支与 `model_input` 元数据）
- `frontend/src/components/HeatmapPreview.vue`（模式下拉、深链、说明）
- `frontend/src/App.vue`（标题/徽标改为“IDW / U-Net 实验”）

## 7. 一句话

**U-Net 已经可以从网页切换使用，但它是明确标注的实验模式；默认仍是 IDW，因为现有数据下 U-Net 没有超过 IDW，跨房间也未验证。**


---

## 8. 户型图切换修复（2026-12-06）

问题：换项目/换户型/重新上传户型图后，热力图可能仍叠加旧图或旧房间尺寸。

修复：

- `HeatmapPreview` 的 key 改为 `当前项目ID + configVersion`，项目或标定变化时强制重挂载；
- 上传户型图成功后 `configVersion += 1`，立即按新 `floorplan_path` 重新请求；
- 保存房间标定成功后同样 `configVersion += 1`；
- 后端 `preview` 每次都用当前项目的 `room_config_json` 与 `floorplan_path`，不会复用其他项目；
- 若项目没有保存标定，才回退到房间预设（room1/room2）。

## 9. 五档颜色改为连续渐变（2026-12-06）

- 热力图颜色不再按五档硬切，改为连续渐变：蓝 → 青 → 黄 → 橙 → 红；
- 五档阈值（`≥45 / 35–45 / 25–35 / 15–25 / 0–15 dB`）只保留为图例刻度；
- 图例改为渐变条 + 五个刻度；
- 分档颜色与渐变方向一致：0–15 最强（红），≥45 最弱（蓝）。


## 10. 项目-户型绑定修复（2026-12-06）

根因：项目表没有 room_id；当项目未保存 room_config 时，`preview` / `predict` 都回退到 room1，所以新建“户型2”项目仍按 12.643×11.737 m 生成。

修复：

- `projects` 新增 `room_id`（room1/room2），旧库自动迁移；名称含“户型2”的旧项目自动回填为 room2；
- 新建项目表单新增“户型1/户型2”选择，并写入 `room_id`；
- `preview` 与 `predict` 的 fallback 使用项目 `room_id`；
- 项目列表返回 `room_id`；
- 无用户标定时，户型图用“按房间长宽比居中铺满”的 fallback，并在热力图下提示“自动铺满，未精确标定；请到 06 面板框选房间”。

实测：room2 项目 `775390e0798f` 现在返回 `w=3.61, d=5.74`、图片 `775390e0798f_da3741d1.png`，不再是 room1。
