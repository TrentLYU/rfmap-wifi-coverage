# WiFiMap 数据采集字典与封存房间规则

> 版本：v1（2026-12-05）
> 用途：为跨户型 / 换 AP 能力采集可训练、可盲测的真实数据
> 配套：`data/collection/collection_dictionary.json`、`data/collection/sealed_rooms.json`

---

## 1. 采集规模（两周试点）

- 新增 **3 个房间**；
- 每房 **2 个 AP 位置**（同一设备移动，记录位置 ID）；
- 每 AP 位置 **30 个有效空间点**；
- 每房至少 **20 个共用测点**（同一位置在两个 AP 下都测，用于配对比较）；
- 每点 **3 个分时读数**（原始值 + 中位数）；
- 共约 **180 条位置级记录**、540 次读数；
- 若预算允许，扩到 5 房，其中 1–2 房封存。

这是试点规格，不保证统计显著；样本量应按房间级配对差的标准差和最小有用改善量再设计。

---

## 2. 字段字典

### 2.1 房间 / 平面图

| 字段 | 类型 | 必填 | 单位/示例 | 说明 |
|---|---|---|---|---|
| `room_id` | string | 是 | `room3` | 全项目唯一 |
| `floorplan_version` | string | 是 | `v1` | 平面图版本 |
| `floorplan_file` | string | 是 | `room3.png` | 原图路径 |
| `width_m` / `depth_m` | float | 是 | `12.643` / `11.737` | 外接矩形内尺寸 |
| `outline_xy_m` | list[[x,y]] | 是 | `[[0,0],[3.6,0],...]` | 房间多边形，逆时针 |
| `origin` | string | 是 | `bottom_left` | 坐标原点 |
| `x_axis` | string | 是 | `right` / `left` | X 正方向；必须与平面图核对 |
| `axis_status` | string | 是 | `verified` / `assumed` | 轴向是否核实 |
| `wall_material` | string | 否 | `brick` | 主要墙体 |
| `notes` | string | 否 | | 异形、复式等 |

### 2.2 AP

| 字段 | 类型 | 必填 | 单位/示例 | 说明 |
|---|---|---|---|---|
| `ap_id` | string | 是 | `ap_a` | 同一房间内唯一 |
| `ap_position_id` | string | 是 | `room3_ap_a` | 位置级 ID |
| `ap_x_m` / `ap_y_m` | float | 是 | `0.9` / `6.0` | 平面图坐标 |
| `ap_z_m` | float | 否 | `1.5` | 离地高度 |
| `ap_status` | string | 是 | `verified` / `assumed` | 坐标是否核实 |
| `band` | string | 是 | `2.4GHz` | 频段 |
| `channel` | int | 否 | `6` | 信道 |
| `bandwidth_mhz` | int | 否 | `20` | 带宽 |
| `tx_power_dbm` | float | 否 | `20` | 发射功率 |
| `tx_power_mode` | string | 否 | `fixed` / `auto` | 自动功率会引入漂移 |
| `device_model` | string | 是 | `AX3000` | AP 型号 |

### 2.3 测量会话 / 终端

| 字段 | 类型 | 必填 | 单位/示例 | 说明 |
|---|---|---|---|---|
| `session_id` | string | 是 | `2026-12-08_room3_a` | 一次连续采集 |
| `timestamp_start` / `timestamp_end` | ISO8601 | 是 | `2026-12-08T10:00:00+08:00` | 时区 |
| `device_model` | string | 是 | `Pixel 8` | 终端 |
| `device_orientation` | string | 是 | `portrait` | 朝向 |
| `device_height_m` | float | 是 | `1.2` | 离地高度 |
| `tool` | string | 是 | `WiFiAnalyzer` | 采集工具 |
| `operator` | string | 否 | `A` | 采集人 |

### 2.4 测点 / 读数

| 字段 | 类型 | 必填 | 单位/示例 | 说明 |
|---|---|---|---|---|
| `point_id` | string | 是 | `room3_a_p01` | 位置级唯一 |
| `x_m` / `y_m` | float | 是 | `3.2` / `4.5` | 平面图坐标 |
| `z_m` | float | 否 | `1.2` | 离地高度 |
| `timestamp` | ISO8601 | 是 | | 单次读数时间 |
| `rssi_raw_dbm` | list[float] | 是 | `[-52,-50,-51]` | 至少 3 次原始值 |
| `rssi_median_dbm` | float | 是 | `-51` | 中位数 |
| `missed` | bool | 是 | `false` | 是否未检出 |
| `wall_between` | bool | 否 | `true` | 与 AP 是否隔墙 |
| `door_state` | string | 否 | `open` / `closed` | 门状态 |
| `furniture_block` | bool | 否 | `false` | 大家具遮挡 |
| `crowd_level` | string | 否 | `low` / `high` | 人流 |
| `notes` | string | 否 | | 异常 |

### 2.5 采集设计

- **分层**：近 AP（<2 m）、中（2–5 m）、远（>5 m）；视距/隔墙；门口；房间边缘；弱信号区（目标 `<−55 dBm`）。
- **共用锚点**：每房固定至少 20 个点，两个 AP 位置都测；用于配对“移动 AP”的效应。
- **重复**：每点至少 3 个分时读数，固定终端朝向/高度；部分锚点换时段重访。
- **分组**：同一位置的重复读数整体进入同一划分，不能同时出现在输入和评分。
- **可达性**：所有候选点必须人可到达；角落点不要贴墙到不可测。

---

## 3. 划分与盲测规则

1. **按房间留出**：测试房间的全部数据在训练/调参/选模期间不可见；
2. **按 AP 位置留出**：同房内 LOO-AP，测试 AP 位置的标签不参与适配；
3. **重复读数按位置分组**：同一 `point_id` 的 3 次读数不能拆分到训练和测试；
4. **测试时只允许**：K 个 RSSI + 户型/AP 几何；不允许目标房间其余点参与早停、斜率、归一化或融合权重；
5. **封存房间**：名单见 `sealed_rooms.json`；封存房间的标签在最终盲评前不得查看；
6. **报告**：逐房间、逐 AP、逐 K 的 MAE/RMSE、配对 Δ、最差房间、档位指标。

---

## 4. 封存房间名单

- `room1`：开发（已有 3 个 AP 位置）；
- `room2`：开发诊断（已有 23 点，已多次查看，不再作为盲测）；
- `room3`、`room4`：计划采集，开发用；
- **`room5`：计划采集并封存，作为最终盲测房间；在最终评估前不查看其标签。**

具体状态以 `data/collection/sealed_rooms.json` 为准。

---

## 5. 最小验收

- 3 房 × 2 AP × 30 点，每房 ≥20 个共用锚点；
- 每点 ≥3 次读数，原始值与中位数都可追溯；
- 所有房间有 `outline_xy_m`、`axis_status`、`ap_status`；
- 封存房间不在开发记录中出现；
- 能按 `room_id`、`ap_position_id`、`point_id` 重建划分清单。
