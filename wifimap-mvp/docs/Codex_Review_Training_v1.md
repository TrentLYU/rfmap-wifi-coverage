# WiFiMap U-Net 训练 v1 — 送审报告

> 用途：给云端 Codex（或其他人）做代码/方法审查
> 日期：2026-12-05
> 项目：室内 Wi-Fi RSSI 热力图重建（科研 / 毕业设计展示）
> 审查方式：**只提问题和最小修改建议，不要直接重写整个训练管线**

---

## 0. 给审查者的一分钟摘要

这是一个「少量稀疏 RSSI 实测点 → 整屋 RSSI 热力图」的 U-Net 原型。

- 输入：房间几何 + AP 位置 + 稀疏 RSSI 点 + 测量掩码 + 家具占用，7 通道，64×64 网格；
- 输出：整屋归一化 RSSI；
- 训练：320 个合成场景预训练（40 epoch，CPU 85 秒）→ 户型1 批次1 微调；
- 评估：真实批次 30% 点作输入、70% 作标签，与 IDW 同口径比较；
- **当前结论：U-Net 在 3/4 真实批次上不如 IDW**（详见 §4），这是需要重点审查的地方。

请重点回答 §7 的问题清单。

---

## 1. 项目背景

- 实验：2.4 GHz Wi-Fi，室内 RSSI 测量；
- 已有 4 组真实数据（合计 247 个有效点）：

| batch | 房间 | 网格 | 有效点 | AP (m) | 备注 |
|---|---|---|---:|---|---|
| room1_batch1 | 12.643×11.737 m 矩形 | 12×12 | 140 | (0.9, 6.0) | 最密，适合监督 |
| room1_batch2 | 同上 | 6×7 | 42 | (11, 12) | AP 来自原表标签，未核实 |
| room1_batch3 | 同上 | 6×7 | 42 | (9, 0) | 同上 |
| room2_batch1 | 3.61×5.74 m L 形 | 5×7 | 23 | (0.5, 4.96) | 截图逐格录入 |

- 缺失值保持缺失，不填 0；原始值与清洗值都保留；
- 数据目录 `data/processed/batches/*.csv`（列：`x_m,y_m,rssi_dbm`）。

Web 端已有：项目/批次管理、户型图标定（长、宽、X 方向、图片框）、IDW 预览。

## 2. 训练设计

### 2.1 坐标与网格

所有场景先转到**画布坐标**：

- 原点在房间左下角，X 向右、Y 向上；
- 固定 64×64 网格覆盖房间外接矩形（不同房间尺寸不改变张量形状）；
- 每个项目的标定差异只作用在变换层：
  - 户型1（X 自右墙）：`x_canvas = length - x_user`；
  - 户型2（X 自左墙）：`x_canvas = x_user`；
- 物理尺度通过 `distance_to_ap` 通道保留（米 / 15）。

### 2.2 输入通道（7）

| # | 通道 | 说明 |
|---:|---|---|
| 0 | room_mask | 房间内 1（v1 都是矩形，所以全 1） |
| 1 | boundary_map | 网格边界 1 |
| 2 | ap_map | AP 高斯热图，σ = 0.7 m |
| 3 | distance_to_ap | 到 AP 的米数 / 15，裁剪到 [0,1] |
| 4 | sparse_rssi | 已知点归一化 RSSI，未知点 0 |
| 5 | measurement_mask | 已知点 1 |
| 6 | furniture_map | 家具占用（合成有，真实暂为 0） |

### 2.3 标签与损失

- 归一化：`(rssi - (-95)) / ((-10) - (-95))`，输出 sigmoid；
- 损失：masked L1，**只在 `target_mask=1` 的格子**计算；
- 真实数据的目标图只在标签点有值，其余为 0 且 mask=0；
- 合成数据目标是稠密的，`target_mask` 全 1。

### 2.4 模型

- 小 U-Net：4 次下采样，通道 16/32/64/128，bottleneck 256，BN + ReLU；
- 输入 7×64×64，输出 1×64×64（sigmoid）；
- 参数量约 1.9M。

### 2.5 数据使用与划分

- **合成预训练**：320 个场景，按场景种子 70/15/15 分 train/val/test；
  - 随机房间尺寸、AP、路径损耗指数、阴影、家具矩形、测点数 8–100；
  - 标签用 log-distance 路径损耗 + 平滑场 + 家具衰减 + 噪声生成（**合成，不是实测**）。
- **户型1 批次1 微调**：5 折；每折 30% 点作输入（约 42 点），70% 作标签（约 98 点）；
  标签再按 70/30 分为微调训练/留出验证（留出标签不参与 loss）。
- **批次2/3、户型2**：只做零样本测试，不参与训练。

### 2.6 训练配置

- 优化器 Adam，lr 1e-3，StepLR（每 10 epoch ×0.5），batch 8，40 epoch；
- 微调：Adam lr 1e-4，固定 300 步/折（无早停）；
- 固定种子；保存 split manifest；
- 环境：Python 3.14.6，torch 2.14.1+cpu，32 逻辑核，CPU 训练 85 秒。

## 3. 代码结构

```text
training/
  synthetic.py    # 合成场景生成（画布坐标、7 通道）
  realdata.py     # 4 个真实批次 → 64×64 场景（输入/标签划分）
  unet.py         # U-Net + masked L1
  train.py        # 预训练、零样本评估、5 折微调、导出
  baseline.py     # IDW 基线（同一划分）
  test_pipeline.py
  runs/v1/        # 权重、model_config、metrics、split manifest
```

关键片段（完整代码在附件 zip）：

```python
# realdata.py：输入/标签按“点”划分，没有重叠
order = list(range(len(points)))
rng.shuffle(order)
input_index = set(order[:n_input])
label_index = order[n_input:]

# unet.py：masked L1
weights = mask.clamp(0.0, 1.0)
loss = (torch.abs(prediction - target) * weights).sum() / weights.sum().clamp(min=1.0)

# train.py：微调时标签再分训练/留出
train_mask, val_mask = split_label_mask(scene.target_mask, seed)
```

## 4. 结果

### 4.1 合成测试集

- MAE **1.73 dB**（域内，说明模型确实拟合了合成规律）。

### 4.2 真实数据（30% 输入 / 70% 标签；3 次随机划分；同划分给 IDW）

| 批次 | IDW MAE | U-Net 零样本 | U-Net 微调后 |
|---|---:|---:|---:|
| room1_batch1 | **1.97 ± 0.04 dB** | 3.77 ± 0.09 dB | 3.35 ± 0.54 dB（5 折） |
| room1_batch2 | **3.71 ± 0.16 dB** | 5.30 ± 0.28 dB | — |
| room1_batch3 | **2.97 ± 0.20 dB** | 5.14 ± 0.74 dB | — |
| room2_batch1 | 5.48 ± 0.72 dB | **4.83 ± 0.38 dB** | — |

- 微调 5 折：3.95 / 3.50 / 2.69 / 2.74 / 3.90 dB；
- 结论：**U-Net 在 3/4 批次上不如 IDW**；room2 上好一点，但只有 23 点、7 个输入点，不能据此宣称优势。

## 5. 已知问题与数据风险

1. 户型1 的 X 方向按“右墙起算”假设，尚未最终确认；
2. 户型1 的 `Y=12` 比室内宽 11.737 m 大 0.263 m（名义网格问题）；
3. 批次2/3 的 AP `(11,12)`、`(9,0)` 来自原表单元格标签，未核实；
4. 户型2 数据来自截图逐格录入，只有 23 点；
5. 真实数据没有家具图（通道 6 全 0）；
6. 合成场景是矩形房间，没有真正的墙体/家具阻挡几何；
7. 30% 输入密度可能过密，IDW 在这种密度下本来就强。

## 6. 复现

```powershell
cd <项目根目录>
python -m unittest training.test_pipeline -v
python -m training.train --scenes 320 --epochs 40
python -m training.baseline
```

产物在 `training/runs/v1/`。

---

## 7. 请重点审查的问题

### A. 数据与评估公平性

1. `build_scene` 的输入/标签按点随机划分，是否有隐性泄漏（同一网格单元的重复点、相邻点相关性）？
2. U-Net 与 IDW 是否用了**完全相同的输入点、标签点、随机种子**？如果不是，如何改？
3. 30% 输入是否太密，导致 IDW 过强？是否应报告 5%/10%/20%/30% 的曲线？
4. 微调的 5 折里，留出标签是否可能通过 BatchNorm 统计量“泄漏”？是否应改用 GroupNorm / 冻结 BN？
5. 指标只在标签点算，是否应同时报告“到最近输入点的距离”分桶误差？

### B. 模型与输入表示

6. 普通卷积 U-Net 对稀疏输入的传播能力是否不足？partial convolution / gated conv 是否更合适？
7. 是否应该把 **IDW 预填结果**作为额外输入通道，让 U-Net 学残差？这是最可能超过 baseline 的改法吗？
8. `distance_to_ap` 的缩放（/15）和 AP 高斯 σ（0.7 m）是否合理？
9. 房间被拉伸到 64×64 会改变长宽比，是否需要额外通道编码真实长宽 / 或改用等比例 padding？
10. `sparse_rssi` 未知点填 0，而 0 也是合法归一化值（对应 -95 dBm），是否会造成歧义？需要单独的 mask 通道是否足够？

### C. 训练策略

11. 320 个合成场景 / 40 epoch 是否足够？合成分布（路径损耗参数、噪声）是否应先用真实数据校准？
12. 微调固定 300 步、无早停，是否过拟合？应该冻结编码器还是全量微调？
13. BatchNorm + batch 8 + 单场景微调（batch 1）是否稳定？是否应换 GroupNorm？
14. 损失只用 L1，是否应加梯度/拉普拉斯项或对强信号加权？

### D. 结论与下一步

15. 在只有 1 个密集场景 + 3 个稀疏场景的条件下，**怎样才算公平地证明 U-Net 有增益**？最小实验集是什么？
16. 如果目标是毕业设计展示，应该优先做“IDW 残差 U-Net”还是“partial conv”，还是先把推理接进网页？
17. 跨 AP / 跨户型结论需要多少样本才有统计意义？现在的 3 seeds / 5 folds 够吗？

---

## 8. 希望审查者输出

- 按 §7 编号逐条回答（同意/不同意 + 理由）；
- 指出**必须修**的 bug 或泄漏（如果有）；
- 给出按优先级排序的 3–5 个最小改动，不要直接重写；
- 如果需要额外实验，给出实验配置（输入密度、种子、指标）。

## 9. 附件清单（zip）

```text
report.md                         # 本文件
training/*.py                     # 训练代码
training/README.md
training/runs/v1/model_config.json
training/runs/v1/training_metrics.json
training/runs/v1/data_split_manifest.json
data/batches/room1_batch1.csv
data/batches/room1_batch2.csv
data/batches/room1_batch3.csv
data/batches/room2_batch1.csv
data/manifest.json
data/quality_report.md
```

权重文件（`best_model.pth`，约 7.8 MB）未放入 zip，需要时另行提供。
