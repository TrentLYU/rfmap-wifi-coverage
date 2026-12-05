# WiFiMap 数据质量报告（Phase 1）

生成时间：`2026-12-04T13:25:06.040565+00:00`  
生成脚本：`tools/prepare_rssi_dataset.py`

## 1. 清洗规则

- **rssi_unit**：dBm
- **positive_values**：缺负号，取相反数（40 -> -40）
- **negative_values**：保持不变
- **blank_cells**：未测量，保持缺失，不填 0
- **processing**：不插值、不平滑、不删除异常值
- **raw_and_clean**：rssi_raw 与 rssi_dbm 同时保留
- **batch_isolation**：不同 batch 不合并，各自保留 AP 与家具布局
- **room1_batch1_x_correction**：0.9, 1.09..11.09 -> 0.9, 1.9..11.9（用户要求）

## 2. 批次汇总

| batch_id | 房间 | 网格位置 | 有效点 | 缺失 | RSSI 范围 (dBm) | AP (m) | AP 状态 |
|---|---|---:|---:|---:|---|---|---|
| `room1_batch1` | 户型1 | 144 | 140 | 4 | -52 – -19 | (0.9, 6) | confirmed_by_user |
| `room1_batch2` | 户型1 | 42 | 42 | 0 | -48 – -9 | (11, 12) | unverified_label |
| `room1_batch3` | 户型1 | 42 | 42 | 0 | -46 – -20 | (9, 0) | unverified_label |
| `room2_batch1` | 户型2 | 35 | 23 | 12 | -49 – -14 | (0.5, 4.96) | confirmed_by_user |

合计：**263** 个网格位置，**247** 个有效点，**16** 个缺失位置。

## 3. 自动检查

| 检查项 | 结果 | 说明 |
|---|---|---|
| `batch_counts` | PASS | room1_batch1=True, room1_batch2=True, room1_batch3=True, room2_batch1=True |
| `totals` | PASS | grid_positions=263, valid_points=247, missing_positions=16 |
| `no_duplicate_positions` | PASS | 0 |
| `no_zero_filled_missing` | PASS | 0 |
| `mask_matches_dbm_presence` | PASS | True |
| `room2_outline_simple` | PASS | area=18.705 m2 |
| `room2_outside_outline_are_unmeasured` | PASS | outside_positions=5, coordinates=[(3.61, 5.0), (0.0, 5.74), (1.0, 5.74), (2.0, 5.74), (3.61, 5.74)] |

## 4. 坐标与数据注意事项

- 户型1 的 X 轴方向：原点在右下角，但 X 数值 0.9→11.9 与图面左右方向的对应关系尚未经用户确认，禁止镜像/翻转。
- 户型1 的 Y=12 m 比室内净深 11.737 m 大 0.263 m，需确认测量基准是内墙、外墙还是图纸外框。
- 户型1 批次2 的 AP (11,12) 与批次3 的 AP (9,0) 来自原表单元格标签，尚未核对。
- 户型1 批次2 在 (8.9,12) 的原始值 9 转为 -9 dBm，明显强于同批其余点，保留未改，建议复核原始记录。
- 户型1 批次2/批次3 的家具中心坐标由“到 x/y 轴距离”换算，轴向尚未与户型图核对。
- 户型2 数据由截图逐格录入，非原始 Excel；户型2 边界多边形由工作簿顶点与布局图重建，待确认。
- 户型2 的 35 个网格位置中有 5 个落在边界多边形外（(3.61, 5.0) 与 y=5.74 行的 x=0/1/2/3.61），均为未测；室内实际未测位置为 7 个。
- 户型1 边界暂用 12.643 × 11.737 的内墙矩形，尚未与户型图逐像素校准。

## 5. 产物

- `data/processed/batches/<batch_id>.csv`：可直接导入网页的 `x_m,y_m,rssi_dbm`。
- `data/processed/batches/<batch_id>_with_mask.csv`：带 raw / mask / status，供训练与追溯。
- `data/processed/rssi_long.csv`：四组合并长表（含缺失行），共 263 行。
- `data/processed/rssi_valid.csv`：247 个有效点。
- `data/processed/room1_outline.csv`、`room2_outline.csv`：边界顶点（待确认）。
- `data/checks/*.svg`：每批实测点分布检查图（不是热力图）。
- `data/manifest.json`：来源哈希、规则、统计与待核对清单。
