# Phase 3 跨房间 / 换 AP 最小交付

> 日期：2026-12-05
> 依据：云端 Codex《跨户型、换 AP 与两周优化计划》中的“DeepSeek 最小交付”①–④
> 运行目录：`training/runs_opt_v2/`

---

## 0. 四项交付状态

| 编号 | 交付 | 状态 |
|---|---|---|
| ① | `deploy_eval` 解除 room2 硬编码；按 room / AP 位置 / 固定划分清单评估；记录源折与 checkpoint 哈希 | 完成 |
| ② | 共享评估函数加入 blend 权重与“四批等权 / 两房等权”两种汇总；验收 α=0/1 端点逐点一致、α=0.5 原始坐标四批等权 3.7568 dB | 完成 |
| ③ | 三折 LOO-AP 源/目标 ID、各房 K 预算、逐点预测、输入隔离测试 | **训练-free 三折完成；NN 三折未训练** |
| ④ | 采集字典与封存房间名单 | 完成 |

---

## 1. ① 通用 `deploy_eval`

`training/deploy_eval.py` 不再写死 room2：

```powershell
python -m training.deploy_eval --room room2_batch1 ^
  --base-mode path_residual ^
  --zero-checkpoint training/runs_opt_v2/c_path/residual_zero.pth ^
  --adapted-checkpoint training/runs_opt_v2/c_path/residual_adapted.pth ^
  --source-fold 4 --source-note "room1 LOO; C path+IDW base" ^
  --out training/runs_opt_v2/c_path
```

输出 `deploy_room2_batch1.json` 记录：

- `room`、房间尺寸、AP 原始/画布坐标、点数；
- `source.zero_checkpoint` / `adapted_checkpoint` 的 **SHA-256**、`source_fold`、`base_mode`；
- `split_manifest`（`generated_split_k` 或外部清单）；
- 每个 K 的 IDW / path_loss / path_residual / blend / residual / zero 指标；
- `input_isolation_ok`：扰动一个外层标签后 8 个输入通道逐元素不变；
- `zero_equals_base_max_abs_diff`：零头与底图的最大差（本次 ≤5.3e-6，浮点误差）。

**固定划分清单模式**已用 `E1_splits.json` 验证：同一 room2 划分下结果与生成划分完全一致（6.68 / 5.76 / 5.10 等）。

---

## 2. ② 共享 blend 评估与验收

`training/evaluation.py`：

- 读取 `E1_per_point.csv` 的 13,540 条评分记录；
- 按 `blend = α·IDW + (1−α)·(物理+IDW残差)` 逐点融合；
- 每个 batch 内 K=3/5/8 等权，再按“四批等权”和“两房等权（房内批次等权）”汇总。

| α | 四批等权 | 两房等权 | batch1 | batch2 | batch3 | room2 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0（纯物理残差） | 3.8914 | 4.1644 | 3.1710 | 4.4115 | 3.2725 | 4.7105 |
| **0.5** | **3.7568** | **4.2745** | **2.6662** | **4.1584** | **2.8926** | **5.3099** |
| 1.0（纯 IDW） | 4.1417 | 4.7967 | 2.9510 | 4.3105 | 3.1986 | 6.1067 |

验收（`training/evaluation.py` 与 `test_evaluation.py`）：

- `α=0` 与 `α=1` 逐点等于对应单方法：**通过**；
- `α=0.5` 四批等权 = **3.7568**（容差 1e-4）：**通过**；
- `α=0.5` 两房等权 = **4.2745**：**通过**。

---

## 3. ③ 三折 LOO-AP（训练-free）

`training/loo_ap.py` 固定三折：

| fold | target | sources |
|---:|---|---|
| 0 | room1_batch1 (AP 0.9,6.0) | batch2, batch3 |
| 1 | room1_batch2 (AP 11,12) | batch1, batch3 |
| 2 | room1_batch3 (AP 9,0) | batch1, batch2 |

目标批每折 K=3/5/8、种子 0–19；目标标签只评分。结果（MAE dB）：

| fold/target | K | IDW | 50/50 | 物理+IDW残差 | 最好 |
|---|---:|---:|---:|---:|---|
| 0 / batch1 | 3 | 2.99 | **2.73** | 3.62 | blend |
| | 5 | 3.06 | **2.69** | 3.06 | blend |
| | 8 | 2.80 | **2.58** | 2.84 | blend |
| 1 / batch2 | 3 | 4.48 | 4.34 | 4.74 | path_loss |
| | 5 | 4.41 | 4.20 | 4.39 | path_loss |
| | 8 | 4.04 | **3.94** | 4.10 | blend |
| 2 / batch3 | 3 | 3.31 | **2.96** | 3.46 | blend |
| | 5 | 3.19 | **2.89** | 3.29 | blend |
| | 8 | 3.10 | **2.82** | 3.07 | blend |

- 训练-free 融合在 7/9 个条件下最好；batch2 的低 K 由纯 path_loss 最好；
- 三折源/目标 ID、AP 坐标、每 K 的可见/评分点数、逐点预测在 `E6_loo_ap.json` / `E6_loo_ap_per_point.csv`；
- **注意**：这是训练-free 的换 AP 诊断，**不是 NN 残差头的 LOO-AP**；NN 三折尚未训练，不能据此说“NN 能换 AP”。

输入隔离：

- `test_evaluation.py` 验证 target 不在 sources 中、三折 target 互异；
- `deploy_eval.input_isolation_ok` 验证扰动外层标签后 8 个输入通道逐元素不变（本次 True）。

---

## 4. ④ 采集字典与封存房间

- `docs/Data_Collection_Dictionary.md`：字段、单位、枚举、分层布点、重复读数、划分规则；
- `data/collection/collection_dictionary.json`：机器可读字段表；
- `data/collection/sealed_rooms.json`：
  - room1：开发；
  - room2：开发诊断（已多次查看，不再盲测）；
  - room3/room4：计划开发；
  - **room5：计划封存**，最终盲测前不查看标签。

最小试点：3 房 × 2 AP 位置 × 30 点，每房 ≥20 个共用锚点，每点 ≥3 次读数。

---

## 5. 测试与复现

```powershell
python -m unittest training.test_evaluation training.test_binning training.test_thresholds training.test_coordinates training.test_sparse training.test_residual training.test_pipeline -v
python -m training.evaluation --out training/runs_opt_v2/E5_blend_acceptance.json
python -m training.loo_ap
python -m training.deploy_eval --room room2_batch1 --base-mode path_residual --source-fold 4 --out training/runs_opt_v2/c_path
```

训练侧 **46 项测试**通过（新增 7 项 blend/deploy/LOO-AP 测试）。

---

## 6. 还没做 / 不能说的

- **NN 残差头的 LOO-AP 三折**：未训练；当前三折是训练-free 诊断；
- **多房间训练**：没有新增房间，无法验证跨户型；
- **room5 封存数据**：尚不存在，只是采集名单；
- 因此现在能支持的上线结论仍只是：IDW 默认，50/50 可作可切换预览；E3/C 留离线。

---

## 7. 三句话

1. **最小交付 ①②④ 完成，③ 完成训练-free 三折**：α=0.5 四批等权复现 **3.7568 dB**，两房等权 4.2745 dB，端点逐点一致。
2. **换 AP 的训练-free 诊断**：50/50 融合在 7/9 个条件下最好；同房间换 AP 位置时物理趋势+局部插值仍可用，但这不等于 NN 能换 AP。
3. **下一步必须先补 3 房 × 2 AP × 30 点的交叉数据**，并封存 room5；NN 的 LOO-AP / 跨房间结论在数据到位前不下。
