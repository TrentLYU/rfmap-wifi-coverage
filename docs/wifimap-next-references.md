# WiFiMap 最新版：公开参考与数据边界

核对日期：2026-12-06。本文记录标准版 / Beta 设计参考，不代表这些外部项目为本地实测结果背书。

## 本项目网站资料

- 仓库：https://github.com/TrentLYU/rfmap-wifi-coverage
- 本地 `README.md` 与线上仓库主页内容一致：第四版为 `wifimap-static/`（浏览器 IDW + 实验 U-Net），完整版为 `wifimap-mvp/`；历史第三版为 `outputs/rfmap-real41/`，第二版为 `outputs/rfmap-70-30/`。
- 本次最新版目录为 `wifimap-next/`；标准版与 Beta 共用工程格式，但使用不同推理入口。旧版结果不覆盖。

## 可复用公开参考

| 来源 | 本次采用的内容 | 许可 / 边界 |
|---|---|---|
| [nevva/wifi-simulator](https://github.com/nevva/wifi-simulator)，固定提交 `8572af693f9752ffe6c9abc7cb26ff866515ecd7` | 对数距离路径损耗、FSPL 参考、墙体/材质衰减、距离指数场景先验；辅助墙体识别交互思路 | MIT。公式与参数先验用于独立实现；未复制其整个网页或图片，未宣称其仿真值是实测值 |
| [jantman/python-wifi-survey-heatmap](https://github.com/jantman/python-wifi-survey-heatmap) | 实测点叠加户型、按 BSSID/频段隔离采集、固定阈值比较不同 AP 位置；信号强度与吞吐量分开 | AGPL-3.0。仅参考工作流程，未复制源代码或示例数据 |
| [NVIDIA Sionna RT Radio Maps](https://nvlabs.github.io/sionna/rt/tutorials/Radio-Maps.html) | 发射功率改变会造成 RSS 平移；无线图是离散网格；墙体/几何会影响覆盖；后续可替换为高保真教师 | 官方文档，核对时页面为 Sionna 2.2.1；当前仓库未引入其运行时、模型或场景文件 |
| [henrique-silva/wifi-heatmap](https://github.com/henrique-silva/wifi-heatmap) | 户型驱动的 Wi-Fi 仿真研究方向参考 | 仓库页未显示许可证；不复制代码、图片或数据 |

## “网上蒸馏”的准确含义

本版不抓取 NetSpot 等商业产品的图片、用户数据或未经授权的结果。蒸馏集由本地脚本按公开物理先验重新生成：随机复杂轮廓、AP、墙体、家具、材质衰减和空间相关扰动；教师产生标签，轻量学生学习相对 Beta 基线的修正。

因此：

1. 蒸馏数据是**合成数据**，只用于让 Beta 学到可复现的几何/校准趋势。
2. 真实准确性只能由 `rfmap/next_evaluate.py` 对四批实测的固定 30% 隐藏点评估说明。
3. 蒸馏模型默认作为实验选项；若真实隐藏点没有改善，不得借合成集高分宣称部署有效。
4. 若后续接入 Sionna RT，应单独保存版本、场景许可、参数、随机种子和导出标签哈希。

## 新工作簿核对结论

- `wifimap-mvp/data/processed/batches/room1_batch2.csv` 与 `room1_batch3.csv`：同一户型的两组 42 点，原表 AP 标签分别为 `(11,12)`、`(9,0)`；这是本报告所称的“两 AP 位置实验”。AP 标签和家具轴向仍是待核对项。
- 根目录 `工作簿1.xlsx`：L 形户型（`room2_batch1`）有 23 个有效 RSSI 点、AP `(0.5,4.96)`、轮廓与家具备注；另一坐标备注没有对应的第二张 RSSI 矩阵，不能虚构为第二批完整实验。
- 所有正数 RSSI 按既有规则补回负号；空白仍是缺失；异常值保留并做敏感性分析，不静默删除。
