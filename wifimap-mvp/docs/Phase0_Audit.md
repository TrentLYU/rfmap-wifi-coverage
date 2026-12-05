# WiFiMap MVP — Phase 0 现状审计 & Phase 1 数据检查报告

> 审计日期：2026-12-04
> 项目目录：`C:\Users\11460\Desktop\WiFi覆盖图以及户型探测\WiFiMap_MVP_v0.1\WiFiMap_MVP`
> 执行人：Codex（DeepSeek Harness 会话）
> 依据：`WiFiMap_Codex_Handoff.md` v1.0

![当前实验工作台](assets/dashboard_2026-12-04.png)

---

## 0. 结论摘要

1. **现有项目可复现启动，已有数据没有丢失。** 后端 `127.0.0.1:8000`、前端 `127.0.0.1:5173`
   均验证通过，页面与数据库正常。
2. **当前数据库只有 1 个实验项目、1 个测量批次、140 个有效 RSSI 点**，与交接文档里
   2026-12-04 10:50 截图的状态完全一致。**没有发现"又导入了数据"的痕迹**：如果之后确实
   导入过，那批数据没有写入这个 `wifimap.sqlite3`。
3. 现有代码是**数据录入 MVP**：项目管理、户型图上传、CSV/Excel 导入、RSSI 正负号清洗、
   批次历史。**没有**户型几何、坐标标定、热力图、U-Net 推理、导出、测试。
4. 交接文档中的四组数据已全部定位并逐点复核：**263 个网格位置 / 247 个有效点 / 16 个缺失**，
   与文档表格一致。已建立**可重复执行的数据管线**（Phase 1），18 项测试全部通过。
5. **必须先确认的 3 件事**（会直接影响热力图方向和训练标签）：
   ① 户型1 的 X 轴方向；② 户型1 的 Y=12 与室内净深 11.737 m 的基准差异；
   ③ 户型1 批次2/3 的 AP `(11,12)`、`(9,0)` 是否真为 AP 坐标。
6. **两个数据陷阱**：直接导入原始 `放家具数据.xlsx` 会得到错误的 X 坐标（1.09…11.09）；
   数据库只保存 `rssi_dbm`，不保存原始值和 mask。

---

## 1. 仓库与运行环境

### 1.1 目录结构（不含 `.venv` / `node_modules` / 缓存）

```text
WiFiMap_MVP/
├─ README.md
├─ .gitignore
├─ sample_data/rssi_long_format_template.csv
├─ backend/
│  ├─ requirements.txt
│  ├─ app/
│  │  ├─ __init__.py
│  │  ├─ main.py                 # FastAPI 入口 + 全部路由 + SQLite 建表
│  │  ├─ data_loader.py          # CSV/Excel 解析、正负号清洗
│  │  └─ models/README.md        # 只有说明，无模型代码
│  └─ data/
│     ├─ wifimap.sqlite3
│     ├─ uploads/ffe51b61a05e_36a09ae0.png
│     └─ measurements/ffe51b61a05e_cde28abd4851.csv
└─ frontend/
   ├─ package.json / package-lock.json / tsconfig.json / vite.config.ts
   ├─ index.html / .env.example
   └─ src/{main.ts, App.vue, api.ts, style.css, vite-env.d.ts}
```

Phase 1 新增（本次）：

```text
├─ tools/prepare_rssi_dataset.py     # 可重复执行的数据构建脚本
├─ tests/test_dataset_rules.py       # 18 项数据规则测试
├─ data/{raw,processed,checks,reference}/...
├─ data/manifest.json
├─ data/quality_report.md
└─ docs/Phase0_Audit.md              # 本报告
```

### 1.2 版本与依赖（实测）

| 组件 | 版本 | 说明 |
|---|---|---|
| Python | 3.14.6 | `backend/.venv` 已存在 |
| FastAPI | 0.165.1 | `requirements.txt` 只写 `>=0.110` |
| Uvicorn | 0.55.0 | |
| pandas | 3.1.2 | |
| NumPy | 2.5.5 | |
| openpyxl | 3.1.5 | |
| PyTorch | **未安装** | 训练/推理所需 |
| Node.js | 26.13.0 | |
| npm | 11.20.0 | |
| Vite | 6.4.6 | `package.json` 写 `^6.0.5` |
| Vue | 3.5.x | |
| Element Plus | 2.8.x | |

### 1.3 Git 状态

**不是 Git 仓库**：`git status` 返回 `fatal: not a git repository`，目录下没有 `.git`。
`.gitignore` 存在但没有生效。**当前没有任何版本回滚能力**，这是本项目目前最大的工程风险之一。

### 1.4 启动验证

| 服务 | 命令 | 结果 |
|---|---|---|
| 后端 | `backend\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000` | ✅ 启动成功，`/api/health` 返回 `{"status":"ok","model_ready":false}` |
| 前端 | `npm run dev`（frontend） | ✅ `VITE v6.4.6 ready`，`http://localhost:5173/` 返回 200 |
| 构建 | `npm run build` | ✅ `vue-tsc --noEmit` 通过；产物 JS 1,047 kB（gzip 344 kB），有 >500 kB 警告 |

> 环境备注：本会话的 DSH 沙箱默认禁止子进程管道（esbuild 报 `spawn EPERM`、Chrome headless
> 无法启动），需要一次性授权才能启动前端/截图。这是**会话沙箱**的限制，不是项目问题；
> 用户自己在 PowerShell 里按 README 启动不受影响。

### 1.5 现有 API

| 方法 | 路径 | 状态 |
|---|---|---|
| GET | `/api/health` | ✅ |
| GET | `/api/projects` | ✅ 返回项目 + 批次数 |
| POST | `/api/projects` | ✅ 创建项目 |
| POST | `/api/projects/{id}/floorplan` | ✅ PNG/JPG/WEBP |
| POST | `/api/projects/{id}/measurements` | ✅ CSV/XLSX/XLSM/XLS |
| GET | `/api/projects/{id}/measurements` | ✅ 批次列表（**不含点数据**） |
| POST | `/api/projects/{id}/predict` | ⚠️ 固定返回 409「模型尚未接入」 |
| GET | `/uploads/*` | ✅ 静态图片 |

---

## 2. 数据库现状

`backend/data/wifimap.sqlite3`，共 2 张表：`projects`、`measurements`。

| 项目 | 值 |
|---|---|
| 项目 ID | `ffe51b61a05e` |
| 项目名称 | 户型1实验 |
| 创建时间 | 2026-12-04T10:11:08Z（本地 18:11） |
| 户型图 | `/uploads/ffe51b61a05e_36a09ae0.png`（1832×1728） |

| 批次 | 值 |
|---|---|
| measurement ID | `cde28abd4851` |
| 原始文件名 | `户型1_批次1_导入.csv` |
| AP | (0.9, 6.0) |
| 频率 | 2.4 GHz |
| 有效点 | 140 |
| RSSI 范围 | -52 ~ -19 dBm |
| 解析格式 | `long` |
| 创建时间 | 2026-12-04T10:50:25Z（本地 18:50） |
| 测量点 | 12×12 网格，x=0.9…11.9，y=0…12，缺 4 点 |

**逐点比对**：数据库中的 140 个点与 `干净数据/户型1_批次1_导入.csv` 完全一致（坐标和 RSSI 均无差异）。

**局限**：`points_json` 每个点只有 `x / y / rssi_dbm`，**没有 `rssi_raw`、`measurement_mask`、
`status`**，也没有批次备注字段。原始正值（例如 40）在入库时已被改成 -40，**原始值不可追溯**。
另外 `file_path` 存的是绝对 Windows 路径，换机器或移动目录会失效。

**结论**：当前数据库确实只有 1 个批次；交接文档提到的"10:52 前后又导入了"没有体现在这个库里。
如果用户确认导入过，请检查是否写到了另一份项目副本。

---

## 3. 代码审计

### 3.1 已实现（可用）

- 创建/列出实验项目；项目下拉选择。
- 户型图上传、静态访问、页面预览。
- CSV/Excel 导入，支持：
  - 长表：`x_m, y_m, rssi_dbm`（含多种别名 `x`、`X坐标`、`信号强度` 等）；
  - 矩阵：首行 X、首列 Y；
  - Excel 优先读取 `RSSI长表` 工作表；
  - 正数转负数、负数保持、空白跳过。
- 导入结果摘要（点数、RSSI 范围、格式）、前 100 点预览、批次历史。
- 模型状态明确显示"未接入"，`/predict` 明确 409，不伪造热力图。
- SQLite 自动建表；CORS 允许 5173。
- README 与实际行为基本一致。

### 3.2 未实现（Phase 2–5 的工作）

- 房间几何/边界多边形、户型图像素↔米标定、room mask。
- 热力图（插值预览或 U-Net）、色标、坐标轴。
- 模型代码、训练脚本、权重、归一化配置、推理 API 请求体。
- 预测结果导出（CSV/图片）。
- 批次删除/编辑、AP 修改、项目重命名。
- **按批次读取测量点的 API**（刷新页面后无法重新显示已导入批次的点）。
- 自动化测试、Git 版本管理、依赖锁定。

### 3.3 问题与风险

| 级别 | 问题 | 影响 |
|---|---|---|
| **P0** | 项目不在 Git 下 | 改错无法回滚；建议 `git init` 后先提交现状 |
| **P0** | 户型1 X 轴方向未确认 | 热力图可能整体镜像；训练标签方向错误 |
| **P0** | 原始矩阵 Excel 的 X 头是 `0.9,1.09,2.09…` | 用户若直接导入 `放家具数据.xlsx`，坐标会错 1 m/列（见 §4.3） |
| **P0** | 数据与清洗脚本在项目外 | 换机器/清理桌面后数据丢失；已由 Phase 1 解决 |
| **P1** | DB 不保存 `rssi_raw` 与 mask | 无法追溯正值原始记录，训练需要重新解析文件 |
| **P1** | 无 `GET points` 接口 | 刷新后统计卡"RSSI 有效点"显示 `—`，热力图无法复用已导入批次 |
| **P1** | 无户型几何/标定 | Phase 2 的热力图没有房间边界可画 |
| **P1** | `predict` 无请求体 | 无法传入 AP/少量实测点，Phase 5 需重新设计 |
| **P2** | SQLite 连接每请求新建且不 `close()` | 长期运行可能积累连接 |
| **P2** | `@app.on_event("startup")` 已弃用 | FastAPI 新版建议 lifespan |
| **P2** | 上传无大小限制、`file_path` 存绝对路径 | 健壮性/可移植性 |
| **P2** | Element Plus 全量引入 | 首屏 JS 1.05 MB |
| **P2** | CORS 写死 5173 | 改端口需改代码 |

---

## 4. 数据审计（Phase 1）

### 4.1 四组数据复核

数据源已从桌面 `干净数据/` 与原始工作簿定位，并复制到 `data/raw/`（只读，SHA-256 见
`data/manifest.json`）。

| batch_id | 房间 | 网格位置 | 有效 | 缺失 | RSSI (dBm) | AP (m) | AP 来源 |
|---|---|---:|---:|---:|---|---|---|
| `room1_batch1` | 户型1 | 144 | 140 | 4 | -52 ~ -19 | (0.9, 6) | 用户明确给出 |
| `room1_batch2` | 户型1 | 42 | 42 | 0 | -48 ~ -9 | (11, 12) | 原表 A1 标签“11,12”，**待核对** |
| `room1_batch3` | 户型1 | 42 | 42 | 0 | -46 ~ -20 | (9, 0) | 原表 A10 标签“9,0”，**待核对** |
| `room2_batch1` | 户型2 | 35 | 23 | 12 | -49 ~ -14 | (0.5, 4.96) | 用户给出 |
| **合计** | | **263** | **247** | **16** | | | |

以上数字与交接文档 §3.2 完全一致。逐点与既有清洗总表比对：**263/263 行 `rssi_raw`、
`rssi_dbm`、`status` 全部一致，0 差异**。

### 4.2 缺失点细节

- 户型1 批次1 的 4 个缺失点全部在 **x=11.9**、y=5.45 / 6.54 / 7.63 / 8.72 的窄条上
  （对应户型图另一侧墙面的中部）。
- 户型2 的 12 个缺失点中，**5 个落在边界多边形之外**：`(3.61, 5.0)` 与 y=5.74 行的
  x=0/1/2/3.61。这些位置本来就不在房间内；**户型2 室内实际未测位置是 7 个**。
  这一点在 Phase 3 生成 room mask 时必须区分 `room_mask` 与 `measurement_mask`。

### 4.3 两个数据陷阱（已验证）

1. **原始矩阵 X 头**：`放家具数据.xlsx` 的列表头是 `0.9, 1.09, 2.09 … 11.09`，用户要求
   按 `0.9, 1.9, 2.9 … 11.9`。现有 `data_loader.py` 的矩阵解析会原样读出 `1.09`；
   若用户直接上传原始 Excel，网页会显示错误坐标且**不会报错**。
   Phase 1 已按用户规则在脚本中修正，并保留 `original_x_header`。
2. **批次3 没有独立表头**：`工作簿1.xlsx` 第二个数据块的 X 坐标只能沿用第一块第 0 行的
   `0.9, 2.9 … 10.9`；文件中没有第二套表头。这一点需要用户确认。

### 4.4 户型几何（Phase 2 输入）

- **户型1**：内墙净宽 12.643 m、净深 11.737 m；外墙 13.123 × 12.357 m。
  目前以 `(0,0)-(12.643,0)-(12.643,11.737)-(0,11.737)` 的矩形近似，**尚未与户型图逐像素标定**，
  也尚未处理两侧墙面的黑色凸出物。
- **户型2**：多边形顶点已从 `工作簿1 2.xlsx`（A21:B26）与布局图重建，面积 18.705 m²：

  ```text
  (0,0) → (3.61,0) → (3.61,4.02) → (3.28,4.02)
        → (3.28,5.74) → (2.13,5.74) → (2.13,5.06) → (0,5.06)
  ```

  注意：工作簿第 26 行把 `(0,5.06)` 写在 `(2.13,5.06)` 前面，按单元格顺序会得到自相交多边形；
  脚本按布局图的相邻关系重建，并校验顶点集合与工作簿完全一致、多边形简单。
  **仍需用户确认。**

### 4.5 未纳入清洗总表的数据

桌面还有 `data.xlsx` / `测试1.csv`：7×7 网格（x=0,2,4,6,8,10.3,12；y=0…12），49 个点，
全部为负值（-30 ~ -51 dBm），没有 AP 信息。它**不在**四组数据中，来源不明（像是早期测试件）。
本次未纳入，建议用户说明用途，或确认可删除/归档。

### 4.6 Phase 1 产物

| 文件 | 内容 |
|---|---|
| `data/processed/batches/<batch_id>.csv` | 可直接导入网页的 `x_m,y_m,rssi_dbm`（与 `干净数据` 中的同名文件逐值一致） |
| `data/processed/batches/<batch_id>_with_mask.csv` | 含 `rssi_raw` / `rssi_dbm` / `measurement_mask` / `status` |
| `data/processed/rssi_long.csv` | 四组合并长表 263 行（含 16 个缺失行） |
| `data/processed/rssi_valid.csv` | 247 个有效点 |
| `data/processed/room1_outline.csv` / `room2_outline.csv` | 边界顶点 |
| `data/checks/*.svg` | 每批实测点分布检查图（非热力图） |
| `data/manifest.json` | 来源哈希、规则、统计、自动检查、待核对清单 |
| `data/quality_report.md` | 数据质量报告 |
| `tools/prepare_rssi_dataset.py` | 可重复执行脚本（数量不符会非零退出） |
| `tests/test_dataset_rules.py` | 18 项测试（符号、缺失、mask、坐标、几何、统计） |

验证命令（项目根目录）：

```powershell
backend\.venv\Scripts\python.exe tools\prepare_rssi_dataset.py
backend\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**结果**：7 项自动检查全部 PASS；18 项测试全部通过。

![四组数据检查图](assets/data_checks_2026-12-04.png)

---

## 5. 交接文档 §10 待核对清单

| # | 项目 | 状态 |
|---|---|---|
| 1 | 仓库结构、框架、依赖、API | ✅ 已核对（本报告 §1、§3） |
| 2 | 数据库内到底几组批次 | ✅ 只有 1 组（`cde28abd4851`，140 点） |
| 3 | `RSSI_cleaned_master.xlsx` 是否在项目内 | ⚠️ 项目内没有；等价文件是桌面 `干净数据/RSSI_全部实测数据清洗总表.xlsx`。已复制为 `data/reference/RSSI_cleaned_master_reference.xlsx` |
| 4 | 户型1 X 轴方向与右下角原点是否一致 | ❌ **未确认**；按“原点在右下角”字面理解，X 应从右墙起算向左递增，但需用户确认 |
| 5 | 户型1 `Y=12` 与净深 11.737 的基准差异 | ❌ **未确认**；见 §5.1 假设 |
| 6 | 批次2/3 AP `(11,12)`、`(9,0)` 是否与原始记录一致 | ❌ **未确认**；仅来自 `工作簿1.xlsx` 单元格标签 |
| 7 | 户型2 完整边界多边形 | ✅ 已重建并校验，**待用户确认** |
| 8 | 户型1 批次2/3 家具原始位置、方向、尺寸 | ⚠️ 已在清洗总表 `家具原始记录` 中保留墙距/轴距，未换算成最终坐标；轴向待定 |
| 9 | 数据库是否保留原始 RSSI 与批次元数据 | ⚠️ 保留 AP/频率/文件名，**不保留 `rssi_raw` 与 mask**；清洗产物中保留 |
| 10 | 热力图区域是占位 UI 还是已有逻辑 | ✅ 纯占位：无任何插值/推理代码，`/predict` 返回 409 |

### 5.1 关于 `Y=12` 的两种解释（需要用户选一个）

- 若原点是**内墙**右下角：Y=12 超出室内净深 0.263 m，落在北墙体内。
- 若原点是**外墙**右下角：内墙底边在 y≈0.38、内墙顶边在 y≈12.117，Y=12 落在室内、
  距北内墙 0.117 m。

另一种更可能的解释：12 行是按 1.09 m 步长铺到 12 m 的**名义网格**，最后一行实际贴北墙，
`12` 只是名义坐标。**这三种解释在热力图上的边界处理不同，必须先确认。**

---

## 6. 下一步建议

### Phase 2（建议先做，不依赖模型）

1. 与用户确认坐标轴、Y 基准、AP 标签。
2. 把户型图与米制坐标做标定（像素/米、原点、方向），保存为 `data/processed/room*_calibration.json`。
3. 生成 room mask（户型1 矩形；户型2 多边形，已验证）。
4. 用第一组 140 点做 IDW / 最近邻插值预览，**明确标注"插值预览，不是 U-Net 预测"**。
5. 前端新增热力图面板：坐标轴（m）、色标（dBm）、AP、实测点、房间外透明。
6. 补充 `GET /api/projects/{id}/measurements/{mid}/points`，刷新后仍能显示点。

### Phase 3–5

按交接文档执行：仿真场景生成 → mask-aware U-Net → 真实数据微调与 baseline 对比 →
FastAPI 推理接入与前端展示。当前环境**未安装 PyTorch**，Phase 3 前需要安装 CPU 版。

### 需要用户提供/确认的信息

1. 户型1 X 轴方向（右墙起算向左，还是左墙起算向右）。
2. 户型1 Y=0 的基准（内墙底边 / 外墙底边 / 名义网格）。
3. 批次2 AP `(11,12)`、批次3 AP `(9,0)` 的原始记录或照片。
4. 户型2 边界多边形是否就是上述 8 个顶点。
5. 批次2 的 `(8.9, 12) = -9 dBm` 是否是 `49` 的录入错误（保留未改，仅确认）。
6. `data.xlsx` / `测试1.csv` 是什么数据，是否保留。
7. 是否同意把项目纳入 Git（建议先提交当前可运行版本）。
