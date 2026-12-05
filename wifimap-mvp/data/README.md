# WiFiMap 数据目录说明

本目录保存 WiFiMap 的实验数据、清洗产物与追溯信息。**`raw/` 中的文件是原始用户数据，只读，不得覆盖或删除。**

```text
data/
  raw/                        原始用户文件（只读副本，SHA-256 见 manifest）
    room1/
      放家具数据.xlsx          户型1 第一次实测（12×12 矩阵 + 家具墙距）
      工作簿1.xlsx             户型1 第二、三次实测（两个 6×7 矩阵）
      floorplan.png           户型1 户型图（用户上传）
    room2/
      工作簿1_2.xlsx          户型2 数据（截图逐格录入）+ 边界顶点 + 家具参数
      furniture_layout.png    户型2 家具/边界示意（衍生图，仅参考）
  processed/                  由 tools/prepare_rssi_dataset.py 生成，可重复执行
    batches/<batch_id>.csv                    可直接导入网页：x_m,y_m,rssi_dbm
    batches/<batch_id>_with_mask.csv          含 rssi_raw / measurement_mask / status
    rssi_long.csv                             四组合并长表（263 行，含缺失）
    rssi_valid.csv                            247 个有效点
    room1_outline.csv / room2_outline.csv     边界顶点（待用户确认）
  checks/                     每批实测点分布检查图（SVG，不是热力图）
  reference/
    RSSI_cleaned_master_reference.xlsx   此前在项目外生成的清洗总表快照（仅作对照）
  manifest.json               来源哈希、规则、批次统计、自动检查、待核对清单
  quality_report.md           人类可读的数据质量报告
```

`reference/` 中的清洗总表是此前 ChatGPT 会话在项目目录之外生成的快照，**不是**权威产物；
权威产物是 `tools/prepare_rssi_dataset.py` 重新生成的结果。两者已逐点比对：
263 个网格位置的 `rssi_raw` / `rssi_dbm` / `status` 完全一致。

## 重新生成

在项目根目录执行（使用后端已有虚拟环境）：

```powershell
backend\.venv\Scripts\python.exe tools\prepare_rssi_dataset.py
backend\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

脚本只读取 `data/raw/`，只写入 `data/processed/`、`data/checks/`、`data/manifest.json` 和
`data/quality_report.md`，并按预期数量（144/140/4、42、42、35/23/12，合计 263/247/16）
自动校验；任何一项不符会返回非零退出码。

## 固定规则

1. 正数 RSSI 视为缺负号：`40 -> -40 dBm`；负数保持原值。
2. 空白单元格 = 未测量，保持缺失，**绝不填 0**。
3. 不做插值、平滑、去噪或异常值删除。
4. `rssi_raw` 与 `rssi_dbm` 同时保留。
5. 不同 `batch_id` 不合并：AP、家具布局、房间各自独立。
6. 户型1 批次1 的 X 列头按用户要求由 `0.9, 1.09, 2.09…` 修正为 `0.9, 1.9, 2.9…`，
   原始列头保存在 `original_x_header`。

## 不得不知的待核对项

- 户型1 原点“右下角”与 X 数值 0.9→11.9 的图面方向关系尚未经用户最终确认，禁止镜像/翻转。
- 户型1 的 `Y=12` 比室内净深 `11.737 m` 大 `0.263 m`，测量基准待确认。
- 户型1 批次2 AP `(11,12)`、批次3 AP `(9,0)` 来自原表单元格标签，待核对。
- 户型2 数据来自截图录入；边界多边形由工作簿顶点 + 布局图重建，待确认。
- 户型1 批次2 的 `(8.9, 12) = -9 dBm` 明显异常，保留未改，建议复核原始记录。
