# WiFiMap MVP

WiFiMap 是一个用于科研展示的室内 Wi-Fi RSSI 数据管理与热力图重建 Web 原型。

第一版包含：
- 创建实验项目
- 上传并预览户型图片
- 导入 CSV / Excel RSSI 数据
- 支持长表格式和矩阵格式
- RSSI 正数自动转为负数，负数保持不变，空白值忽略
- 保存 AP 坐标、频率和测量数据摘要
- 预留 U-Net 推理接口；未接入真实模型前不会生成伪造预测结果

## 技术栈
- Frontend: Vue 3 + TypeScript + Vite
- Backend: Python + FastAPI
- Data: Pandas + NumPy
- Database: SQLite
- Model (later): PyTorch U-Net

## 1. 启动后端

建议 Python 3.10 或更新版本。

Windows PowerShell:
```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

macOS / Linux:
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

后端地址：http://127.0.0.1:8000  
接口文档：http://127.0.0.1:8000/docs

## 2. 启动前端

另开一个终端：
```bash
cd frontend
npm install
npm run dev
```

浏览器打开 Vite 输出的本地地址，通常是 http://localhost:5173。

如后端不是默认地址，复制 `frontend/.env.example` 为 `frontend/.env`，修改 `VITE_API_BASE_URL`。

## 3. RSSI 文件格式

支持两种格式：

### A. 长表格式（推荐）
列名使用 `x_m`, `y_m`, `rssi_dbm`：

```csv
x_m,y_m,rssi_dbm
0,0,49
1,0,38
0,1,-36
```

导入后正数会按项目约定转换为负数，例如 49 -> -49 dBm。

### B. 矩阵格式
第一行是 X 坐标，第一列是 Y 坐标，例如：

| Y\\X (m) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| 0 | 49 | 38 | 41 |
| 1 | 36 | 34 | 31 |

空白单元格视为未测量，不会填成 0。

如果 Excel 有 `RSSI长表` 工作表，系统优先读取该工作表；否则尝试识别其他工作表的长表或矩阵格式。

## 4. 当前阶段的边界

- 当前版本负责数据录入、存储、预览和接口准备。
- U-Net 权重、网络结构和训练/推理预处理必须一致后，才能接入真实预测。
- `/api/projects/{project_id}/predict` 当前会明确返回模型未接入状态，不会用插值结果冒充 U-Net 输出。
- 户型图上传后会保存到 `backend/data/uploads/`。
- SQLite 数据库会在首次启动时自动创建。

## 5. 下一步

1. 用你们的户型 1 / 户型 2 数据实际导入，检查坐标与 RSSI。
2. 补充户型轮廓和家具编辑器。
3. 固定 U-Net 的输入通道、栅格分辨率和归一化配置。
4. 接入训练好的 PyTorch 权重和推理流程。

## 6. 插值预览（Phase 2）

网页底部新增 **「RSSI 插值预览」** 面板：选择批次后，用全部实测点做反距离加权（IDW）插值，
叠加到户型图上，显示坐标轴、AP、实测点、dBm 色标和房间边界；房间外不着色。
**该面板不是 U-Net 预测**，页面与接口都显式标注 `is_model_prediction: false`。

新增接口：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/rooms` | 内置房间几何（户型1 矩形 / 户型2 多边形） |
| GET | `/api/projects/{id}/room` | 当前项目的房间标定（或未标定） |
| PUT | `/api/projects/{id}/room` | 保存房间长、宽、X 方向、图片框（可选多边形轮廓） |
| GET | `/api/projects/{id}/measurements/{mid}/points` | 批次全部实测点（不再只有前 100 个） |
| GET | `/api/projects/{id}/measurements/{mid}/preview` | IDW 预览网格，参数 `room`（未标定时使用）、`cell_size`、`power` |

坐标与标定：

- **每个项目独立标定**：在网页「房间与坐标标定」面板填写图上标注的长、宽（左右为长、上下为宽），选择 X 方向，
  再在户型图上点两个对角内角框选房间 → 图片像素与米的对应关系随之确定。
- 标定保存在项目表的 `room_config_json` 字段；预览接口优先使用项目标定，未标定时回退到内置户型1。
- 内置预设：户型1 `12.643 × 11.737 m`（X 自右墙）；户型2 L 形 `18.705 m²`（X 自左墙）。
  这两个预设仍可通过 `/api/rooms` 查询，`preview?room=room2` 也可用于测试。
- 页面上的「X 轴镜像」开关可在两种左右方向之间切换，用于对照户型图核对方向。
- 字段映射：`width_m` = 长（X 方向），`depth_m` = 宽（Y 方向）；长、宽都填墙内净尺寸（不含墙厚）。

后端模块：`backend/app/rooms.py`（房间几何 + 标定）、`backend/app/interpolation.py`（IDW）。
测试：`tests/test_phase2_preview.py`。
