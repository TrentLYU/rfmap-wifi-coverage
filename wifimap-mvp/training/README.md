# WiFiMap U-Net 训练（v1）

本目录是 Phase 3 的第一版训练管线：**合成数据预训练 + 真实批次微调/验证**。
目标不是刷精度，而是把「数据 → 训练 → 导出权重 → 指标」整条链路跑通。

## 1. 运行环境

用**系统 Python**（已装 `torch 2.14.1+cpu`，32 逻辑核），不是 `backend/.venv`
（那个环境只有推理依赖，没有 torch）：

```powershell
cd <项目根目录>
python -c "import torch; print(torch.__version__)"
```

不需要 numpy / pandas；训练代码只用 torch + 标准库。

## 2. 命令

```powershell
# 单元测试（形状、确定性、坐标翻转、mask）
python -m unittest training.test_pipeline -v

# 冒烟训练：48 个场景、2 epoch，约 5 秒
python -m training.train --smoke

# 正式 v1：320 个合成场景、40 epoch，约 1.5 分钟（CPU）
python -m training.train --scenes 320 --epochs 40

# IDW 基线（与 U-Net 用同一批真实划分）
python -m training.baseline
```

数据默认读 `data/processed/batches/`；如目录不同用 `--data-dir` 指定。

## 3. 坐标约定（重要）

所有输入/标签先转到**画布坐标**：

- 原点在房间左下角，X 向右、Y 向上；
- 网格固定 64×64，覆盖房间外接矩形（房间大小不影响张量形状）；
- 每个项目的标定差异只体现在变换层：
  - 户型1（X 自右墙）：`x_画布 = 长 - x_用户`；
  - 户型2（X 自左墙）：`x_画布 = x_用户`；
- 物理尺度通过 `distance_to_ap` 通道（米 / 15）保留。

因此模型学的是画布上的物理规律，不会把“户型1 的轴方向”记进去。

## 4. 输入通道（7）

```text
0 room_mask          房间内 1
1 boundary_map       房间边界 1
2 ap_map             AP 高斯热图（σ=0.7 m）
3 distance_to_ap     到 AP 的米数 / 15
4 sparse_rssi        已知点的 RSSI（归一化），未知为 0
5 measurement_mask   已知点 1
6 furniture_map      家具占用（v1 合成场景有，真实数据暂为 0）
```

标签：`(rssi - (-95)) / ((-10) - (-95))`，输出 sigmoid，反归一化回 dBm。
损失：**只在 `target_mask=1` 的格子**算 masked L1。

## 5. 数据用法

| 数据 | 用途 |
|---|---|
| 合成场景（320） | 预训练；70/15/15 按场景种子划分 |
| 户型1 批次1（140 点） | 微调 + 5 折留出评估；每折 30% 点作输入、70% 作标签，标签再分 70/30 做训练/验证 |
| 户型1 批次2/3（42 点） | 零样本跨 AP 测试 |
| 户型2 批次1（23 点） | 零样本跨户型测试 |

不做插值造标签、不平滑、不填缺失；不同批次不混。

## 6. v1 结果（真实数据，30% 输入 / 70% 标签，3 次随机划分）

| 批次 | IDW MAE | U-Net 零样本 | U-Net 微调后 |
|---|---:|---:|---:|
| room1_batch1 | **1.97 dB** | 3.77 dB | 3.35 ± 0.54 dB（5 折） |
| room1_batch2 | **3.71 dB** | 5.30 dB | — |
| room1_batch3 | **2.97 dB** | 5.14 dB | — |
| room2_batch1 | 5.48 dB | **4.83 dB** | — |

合成测试集：U-Net MAE **1.73 dB**（域内）。

**结论（必须如实说）：v1 的 U-Net 在 3/4 的真实批次上还不如 IDW。**
原因很可能是：30% 的输入点已经比较密，IDW 在这种密度下非常强；而普通 U-Net 对
稀疏输入的传播能力不足，合成域与真实域也有差距。room2 上 U-Net 更好，但只有 23 个点，
样本太小，不能据此宣称优势。

## 7. 产物

`training/runs/v1/`：

- `best_model.pth`：合成预训练最佳权重（含 config）；
- `best_model_finetuned.pth`：批次1 微调后权重；
- `model_config.json`：通道、网格、归一化、坐标约定；
- `training_metrics.json`：训练曲线、零样本/微调指标；
- `data_split_manifest.json`：随机种子与场景划分（可复现）。

## 8. 下一步（v2）

1. **部分卷积 / gated conv**：让稀疏值真正传播，而不是靠普通卷积“猜”；
2. **IDW 预填通道**：把 IDW 结果作为额外输入，让 U-Net 学残差——最容易超过 baseline；
3. **更稀疏输入**（5–10%）再比一次：IDW 会明显退化，才是 U-Net 该赢的场景；
4. 微调加早停（按留出标签），避免 300 步固定过拟合；
5. 合成域更真实：墙体和家具的阻挡衰减、非矩形房间、参数用真实数据校准；
6. 训练完把 `best_model.pth` 接到后端推理（Phase 5）。

## 9. 已知问题

- 户型1 的 X 方向仍按“右墙起算”假设；批次2/3 的 AP 来自原表标签，未核实；
- 户型2 数据来自截图录入，只有 23 点；
- 真实数据没有家具图（通道 6 全 0）；
- 训练只用了 CPU；有 CUDA 时 `train.py` 会自动可用（当前未接入 `.to(device)`，v2 再加）。

---

## 10. v1.1：AP 修复、公平比较与 IDW 残差

v1 有一个坐标 bug：测点按 `x_from_right` 翻转了，但 AP 没有翻转，导致户型1 的 AP 热图
和距离通道在错误的一侧。v1.1 已修复，并补齐公平比较：

```powershell
python -m unittest training.test_coordinates training.test_residual training.test_pipeline -v
python -m training.baseline
python -m training.compare_ap_fix
python -m training.fair_compare
python -m training.density_sweep
python -m training.residual_compare --fair-json training/runs_opt_v1/fair_compare.json
```

关键结果（固定 v1 权重）：

| 项目 | 结果 |
|---|---|
| AP 修复（批次1/2/3） | MAE 3.77/5.30/5.14 → **2.71/4.39/3.81 dB** |
| 42/69/29 公平比较 | IDW42 **2.09**、U-Net42 2.40、U-Net+69 2.86、IDW111 **2.08** |
| 5–30% 密度（20 seeds） | 户型1 IDW 全胜；户型2 U-Net 更好 |
| IDW 残差（只训头） | **4.53 dB，负结果** |
| 测试 | 训练侧 27 项通过 |

产物在 `training/runs_opt_v1/`，完整分析见 `docs/Phase3_Optimization_Report.md`。

---

## 11. 决策实验 E1–E3（2026-12-05）

`powershell
python -m unittest training.test_binning training.test_coordinates training.test_sparse training.test_residual -v
python -m training.budget_eval
python -m training.sparse_eval --v1-checkpoint training/runs/v1/best_model.pth --sparse-checkpoint training/runs/sparse3_8_e100/best_model.pth
python -m training.fair_compare --out training/runs_opt_v2/E3_fair_corrected.json
python -m training.residual_compare --fair-json training/runs_opt_v2/E3_fair_corrected.json --out training/runs_opt_v2/E3_residual_corrected.json
`

- E1：K=3/5/8 × 20 seeds，IDW/路径损耗/路径+残差；复现决策表（差 ≤0.01 dB）；五档统计与固定图例；
- E2（D，3–8 点预训练）：**负结果**，4 批 × K 全部不如 v1（+0.35~+3.18 dB）；
- E3（修正残差）：**1.98 ± 0.08 dB**，优于 IDW111 2.08 与普通适配 2.53；档位准确率 91.73% vs 88.97%；
- 历史 4.53 dB 是加载/早停/验证划分 bug 导致，已修正；
- 网页已改为连续 dBm + 固定五色图例。

完整报告：docs/Phase3_Decision_Report.md。

---

## 12. 第二轮验收修正

```powershell
python -m unittest training.test_binning training.test_thresholds training.test_coordinates training.test_sparse training.test_residual training.test_pipeline -v
python -m training.e1_export
python -m training.deploy_eval
```

- 修复 macro-F1 对“有支持但未被预测档”的错误排除；回归用例 `[-50,-40] vs [-40,-40]` → 0.3333；
- E1 导出 `E1_splits.json`、`E1_cell_spatial_per_point.csv`（82,752 行）、`E1_buckets.json`、固定开发集常猜档；
- E3 保存 `residual_zero.pth` / `residual_adapted.pth` / `residual_fold0..4.pth`，逐折记录 `initial_val_mae` 与 `best_step`，`E3_per_point.csv` 复核 133/145；
- 独立房间部署：room2 K=3/5/8 下冻结残差 6.63/5.98/5.38 dB，IDW 6.68/6.13/5.48，路径+IDW残差 5.10/4.58/4.43；**冻结残差不优于训练-free 物理残差，网页继续 IDW + 五色**；
- 前端悬停单格显示连续 dBm，图例注明两弱档无实测；新增前后端阈值一致性测试；
- 训练侧 39 项测试全部通过。
