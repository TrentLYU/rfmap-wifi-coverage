# Phase 3 — U-Net 训练 v1（合成预训练 + 真实微调）

> 日期：2026-12-05
> 目标：跑通「合成数据 → 训练 → 真实批次验证 → 导出权重」的完整链路，
> 并和 IDW baseline 做同口径比较。

## 1. 做了什么

| 文件 | 作用 |
|---|---|
| `training/synthetic.py` | 随机房间/AP/路径损耗/家具/稀疏点的合成场景生成器 |
| `training/realdata.py` | 四个真实批次 → 画布坐标 + 64×64 网格 |
| `training/unet.py` | 小 U-Net（7 通道输入，masked L1） |
| `training/train.py` | 预训练、零样本评估、批次1 五折微调、导出 |
| `training/baseline.py` | IDW 基线（同一划分） |
| `training/test_pipeline.py` | 形状/确定性/坐标翻转/mask 测试 |
| `training/runs/v1/` | 权重、config、指标、划分清单 |

## 2. 坐标约定

所有场景先转到**画布坐标**：原点在左下角，X 向右、Y 向上，64×64 覆盖房间外接矩形。
户型1（X 自右墙）做 `x_画布 = 长 - x_用户`，户型2（X 自左墙）不变。
模型学画布上的物理规律，每个户型的标定差异只影响这一层变换。

输入通道：room_mask、boundary、AP 热图、到 AP 的距离、稀疏 RSSI、测量 mask、家具。

## 3. 数据用法

- 合成 320 个场景：70/15/15 按场景种子划分；
- 户型1 批次1：30% 点作输入、70% 作标签，标签再分 70/30 训练/验证，5 折；
- 批次2/3、户型2：零样本测试，不参与训练。

## 4. 结果（真实数据，30% 输入 / 70% 标签）

| 批次 | IDW MAE | U-Net 零样本 | U-Net 微调 |
|---|---:|---:|---:|
| room1_batch1 | **1.97 dB** | 3.77 dB | 3.35 ± 0.54 dB |
| room1_batch2 | **3.71 dB** | 5.30 dB | — |
| room1_batch3 | **2.97 dB** | 5.14 dB | — |
| room2_batch1 | 5.48 dB | **4.83 dB** | — |

合成测试集 MAE：**1.73 dB**（域内）。

## 5. 结论

**v1 的 U-Net 在 3/4 真实批次上没有超过 IDW。** 这是必须如实报告的结果：

- 30% 的输入点已经比较密，IDW 在这种密度下非常强；
- 普通 U-Net 对稀疏值的传播能力不足，合成域与真实域有差距；
- room2 上 U-Net 更好，但只有 23 点、7 个输入点，样本太小。

因此当前**不能宣称 U-Net 优于插值**，也不能宣称跨户型泛化能力。

## 6. v2 计划

1. 部分卷积 / gated conv，让已知值沿空间传播；
2. 增加 **IDW 预填通道**，让 U-Net 学残差（最可能超过 baseline）；
3. 在 5%–10% 输入密度下重新比较（IDW 会退化，才是 U-Net 的用武之地）；
4. 微调加早停，按留出标签选模型；
5. 合成域加入墙体/家具阻挡和非矩形房间，用真实数据校准传播参数；
6. 接入后端推理（Phase 5）。

## 7. 复现

```powershell
cd <项目根>
python -m unittest training.test_pipeline -v
python -m training.train --scenes 320 --epochs 40
python -m training.baseline
```

详细说明见 `training/README.md`。
