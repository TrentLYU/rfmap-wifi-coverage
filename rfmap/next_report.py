"""生成最新版实测报告、图表和离线单文件应用。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from .next_model import FURNITURE, GRADE_COLORS, predict_grid

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rfmap-next"
METHOD_NAMES = {"standard": "标准版（70% 拟合先验）", "standard_leave_batch_out": "标准版（留批次）",
                "third_prior": "第三版物理先验", "beta": "Beta（70% 锚点）",
                "beta_distilled": "Beta 蒸馏实验", "idw": "普通 IDW（70%）", "majority": "多数类参考"}


def _fmt(value):
    return "—" if value is None else f"{value:.3f}"


def _figure_style():
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140


def _metric_figure(metrics, figures):
    labels = ["标准版\n70/30", "标准版\n留批次", "Beta\n70% 锚点", "Beta 蒸馏\n70% 锚点", "IDW\n70% 锚点", "Beta\n仅 8 锚点", "IDW\n仅 8 锚点"]
    values = [metrics["overall"]["standard"]["mae_db"], metrics["overall"]["standard_leave_batch_out"]["mae_db"],
              metrics["overall"]["beta"]["mae_db"], metrics["overall"]["beta_distilled"]["mae_db"],
              metrics["overall"]["idw"]["mae_db"], metrics["few_shot_overall_pooled"]["beta"]["mae_db"],
              metrics["few_shot_overall_pooled"]["idw"]["mae_db"]]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    colors = ["#6f8e88", "#a7b4ae", "#27795f", "#d99a55", "#8a9bb4", "#4b9c7d", "#a9b7c9"]
    bars = ax.bar(labels, values, color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylabel("MAE / dB（越低越好）")
    ax.set_title("同一批 75 个隐藏点：真实 RSSI 误差")
    ax.set_ylim(0, max(values) * 1.22)
    ax.grid(axis="y", alpha=.2)
    fig.text(.5, .01, "Beta8 / IDW8 为 20 个固定种子的 pooled 结果；不是新增独立测点。", ha="center", color="#657776")
    fig.tight_layout(rect=[0, .05, 1, 1])
    fig.savefig(figures / "metrics_comparison.png", bbox_inches="tight")
    plt.close(fig)


def _two_ap_figure(figures):
    rows = list(csv.DictReader((OUT / "predictions.csv").open(encoding="utf-8-sig")))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, batch, ap in zip(axes, ("room1_batch2", "room1_batch3"), ((11, 12), (9, 0))):
        selected = [r for r in rows if r["batch"] == batch and r["method"] == "beta"]
        x = np.array([float(r["x"]) for r in selected]); y = np.array([float(r["y"]) for r in selected])
        truth = np.array([float(r["truth_dbm"]) for r in selected])
        pred = np.array([float(r["pred_dbm"]) for r in selected])
        scatter = ax.scatter(x, y, c=truth, cmap="viridis", vmin=-55, vmax=-25, s=90, edgecolor="white")
        for px, py, pv in zip(x, y, pred):
            ax.text(px + .12, py + .12, f"{pv:.0f}", fontsize=8, color="#183b3b")
        ax.set_title(f"{batch} · AP 原标签 ({ap[0]},{ap[1]})")
        ax.set_xlabel("画布 x / m"); ax.set_ylabel("画布 y / m"); ax.grid(alpha=.18); ax.set_aspect("equal")
    fig.subplots_adjust(left=.07, right=.88, bottom=.15, top=.8, wspace=.28)
    color_axis = fig.add_axes([.91, .2, .018, .52])
    fig.colorbar(scatter, cax=color_axis, label="隐藏点实测 RSSI / dBm")
    fig.suptitle("两个 AP 批次：圆点颜色为实测，旁边数字为 Beta 预测 dBm", y=.96)
    fig.savefig(figures / "two_ap_experiment.png", bbox_inches="tight")
    plt.close(fig)


def _l_shape_figure(figures):
    project = json.loads((ROOT / "wifimap-next/sample_project.json").read_text(encoding="utf-8"))
    heat = predict_grid(project, "beta", grid_n=64)
    w, d = project["room"]["width_m"], project["room"]["depth_m"]
    values = np.where(heat["inside_room"], heat["rssi_dbm"], np.nan)
    grades = np.where(heat["inside_room"], heat["grade"], np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    im = axes[0].imshow(values, origin="lower", extent=[0, w, 0, d], cmap="viridis", vmin=-70, vmax=-25)
    axes[1].imshow(grades, origin="lower", extent=[0, w, 0, d], cmap=ListedColormap(GRADE_COLORS), vmin=1, vmax=5)
    for ax, title in zip(axes, ("连续 RSSI / dBm", "五档自动标注")):
        points = project["points"]
        ax.scatter([p["x"] for p in points], [p["y"] for p in points], s=35, facecolor="white", edgecolor="#183b3b")
        ax.scatter([project["ap"]["x"]], [project["ap"]["y"]], marker="*", s=190, facecolor="#d99a55", edgecolor="white")
        ax.set_title(title); ax.set_xlabel("x / m"); ax.set_ylabel("y / m"); ax.set_aspect("equal")
    fig.colorbar(im, ax=axes[0], shrink=.8)
    fig.suptitle("真实 L 形 room2 示例：8 个可见锚点（非外测成绩）")
    fig.tight_layout()
    fig.savefig(figures / "beta_l_shape_example.png", bbox_inches="tight")
    plt.close(fig)


def _report(metrics, distillation, checks):
    overall_order = ["standard", "standard_leave_batch_out", "third_prior", "beta", "beta_distilled", "idw", "majority"]
    lines = ["# WiFiMap 最新版：标准版 / Beta 实测评估", "",
             "> 结论先行：这是已有四批数据上的固定 70/30 **回顾性留出**，不是新房间盲测。75 个外测点全部属于“非常好”，五档完整分类能力尚未被数据验证。", "",
             "## 1. 交付内容", "", "- `app.html`：无需安装的单文件离线应用，可切换标准版与 Beta。",
             "- 标准版：户型图、米制尺寸、AP、墙体与家具 → 连续 RSSI + 五档覆盖，不读取 RSSI 锚点。",
             "- Beta：复杂多边形、墙体候选识别、家具与 3–8 个锚点 → 锚点校准、遮挡感知残差与自动标注。",
             "- `metrics.json`、`predictions.csv`、`few_shot_predictions.csv`、`split.json`：可复查指标与逐点结果。",
             "- `distilled_model.json`、`distillation_samples.csv`、`distillation_metrics.json`：合成蒸馏模型、数据与独立指标。", "",
             "## 2. 五档定义", "", "| 档数 | 名称 | RSSI / dBm |", "|---|---|---|",
             "| 1 | 很差 | < −80 |", "| 2 | 较差 | −80 至 < −70 |", "| 3 | 一般 | −70 至 < −60 |",
             "| 4 | 好 | −60 至 < −50 |", "| 5 | 非常好 | ≥ −50 |", "",
             "RSSI 强度不等于吞吐量、时延或网速。旧第四版页面中的正 dB 档位不与本版混用。", "",
             "## 3. 数据与 30% 隐藏点", "", "四批共 247 个有效点：140 + 42 + 42 + 23；逐批取整后 172 训练 / 75 测试，即 69.64% / 30.36%。同一批训练与测试 ID 无交集。", "",
             "两个 AP 实验为 `room1_batch2` / `room1_batch3`，各 42 点，原表 AP 标签为 `(11,12)` / `(9,0)`。根目录 `工作簿1.xlsx` 是 room2 的 23 点 L 形数据；另一个 AP 坐标备注没有对应第二张 RSSI 矩阵。", "",
             "![模型误差](figures/metrics_comparison.png)", "", "## 4. 真实隐藏点总体结果", "",
             "| 方法 | n | MAE / dB | RMSE / dB | 五档准确率 | 多数类准确率 |", "|---|---:|---:|---:|---:|---:|"]
    for key in overall_order:
        if key not in metrics["overall"]:
            continue
        row = metrics["overall"][key]
        lines.append(f"| {METHOD_NAMES[key]} | {row['n']} | {_fmt(row['mae_db'])} | {_fmt(row['rmse_db'])} | {100*row['accuracy']:.2f}% | {100*row['majority_accuracy']:.2f}% |")
    lines += ["", "### Beta 只提供 8 个锚点", "", "每批只从训练侧抽 8 点，20 个固定种子复跑；75 个外测点始终不变。表中 1500 是重复评估次数，不是 1500 个独立房间测点。", "",
              "| 方法 | 重复评估 n | MAE / dB | RMSE / dB | 五档准确率 |", "|---|---:|---:|---:|---:|"]
    for key in ("beta", "beta_distilled", "idw", "majority"):
        row = metrics["few_shot_overall_pooled"][key]
        name = {"beta": "Beta 默认", "beta_distilled": "Beta 蒸馏实验", "idw": "普通 IDW", "majority": "多数类参考"}[key]
        lines.append(f"| {name} | {row['n']} | {_fmt(row['mae_db'])} | {_fmt(row['rmse_db'])} | {100*row['accuracy']:.2f}% |")
    lines += ["", "## 5. 分批结果（含两个 AP 位置）", "", "| 批次 | 训练 / 测试 | 标准 MAE | Beta70 MAE | Beta8 MAE（20 次均值） | IDW70 MAE |", "|---|---:|---:|---:|---:|---:|"]
    for batch, row in metrics["batches"].items():
        lines.append(f"| `{batch}` | {row['train']} / {row['test']} | {_fmt(row['methods']['standard']['mae_db'])} | {_fmt(row['methods']['beta']['mae_db'])} | {_fmt(row['few_shot_k8']['beta']['mae_db_mean'])} | {_fmt(row['methods']['idw']['mae_db'])} |")
    lines += ["", "![两个 AP 批次](figures/two_ap_experiment.png)", "", "## 6. 怎样解读“准确性”", "",
              f"- **连续 RSSI**：标准版 MAE **{metrics['overall']['standard']['mae_db']:.3f} dB**；Beta70 **{metrics['overall']['beta']['mae_db']:.3f} dB**；Beta8 **{metrics['few_shot_overall_pooled']['beta']['mae_db']:.3f} dB**。",
              f"- **跨批次更严格参考**：标准版留批次 MAE **{metrics['overall']['standard_leave_batch_out']['mae_db']:.3f} dB**，比同批先验差，说明换场景仍有泛化损失。",
              "- **五档**：表面准确率很高，但外测支持为 `[0,0,0,0,75]`，始终猜“非常好”也为 100%；该指标不能证明对很差/较差/一般/好的识别能力。",
              f"- **异常点敏感性**：仅排除已标记的 −9 dBm 点，标准版 MAE 为 **{metrics['quality_sensitivity']['methods']['standard']['mae_db']:.3f} dB**，Beta70 为 **{metrics['quality_sensitivity']['methods']['beta']['mae_db']:.3f} dB**；主结果仍保留异常点。", "",
              "## 7. 蒸馏结果与默认选择", "",
              f"200 个合成场景（160 训练 / 40 测试，每场景 8 锚点 + 24 查询）上，Beta MAE **{distillation['beta']['mae_db']:.3f} dB**，蒸馏学生 **{distillation['distilled']['mae_db']:.3f} dB**；真实 Beta8 则从 **{metrics['few_shot_overall_pooled']['beta']['mae_db']:.3f}** 变为 **{metrics['few_shot_overall_pooled']['beta_distilled']['mae_db']:.3f} dB**。", "",
              "因此蒸馏修正**没有通过本次收益检验，默认关闭**。公开参考、许可与合成边界见 `docs/wifimap-next-references.md`。", "",
              "## 8. 功能与限制", "",
              "- 可添加家具：" + "、".join(spec["label"] for spec in FURNITURE.values()) + "；位置、尺寸、旋转、衰减均可改。",
              "- 家具默认衰减是工程假设；四批评估的家具几何通道为空，不能把实测 MAE 解释为家具材质模型已验证。",
              "- 墙体识别只产生横/竖候选，必须人工确认；任意图片的自动户型理解尚未达到可靠无人值守。",
              "- 户型图按外接框标定；斜墙、弯曲墙、多楼层、多 AP、5/6 GHz 与真实材质需要扩展采集和模型。",
              "- 页面风险提示是启发式相对指标，不是统计置信区间。", "",
              "## 9. L 形 Beta 示例", "", "![L 形示例](figures/beta_l_shape_example.png)", "",
              "此图只演示 room2 的 8 个可见锚点和自动五档标注，不作为外测成绩。", "",
              "## 10. 复现与检查", "", "```bash", ".venv/bin/python -m rfmap.next_distill --scenes 200", ".venv/bin/python -m rfmap.next_evaluate", ".venv/bin/python -m rfmap.next_selfcheck", ".venv/bin/python -m rfmap.next_report", "```", "",
              f"本次自检 **{checks['count']}/{checks['count']} 通过**；Python/JavaScript 最大绝对差 **{checks['checks'][-1]['detail']['max_abs_db']:.6f} dB**。", ""]
    return "\n".join(lines)


def _bundle_app():
    source = ROOT / "wifimap-next"
    html = (source / "index.html").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="styles.css">',
                        "<style>\n" + (source / "styles.css").read_text(encoding="utf-8") + "\n</style>")
    for name in ("standard_model.js", "distilled_model.js", "evaluation.js", "sample_project.js", "model.js", "app.js", "boot.js"):
        tag = f'<script src="{name}"></script>'
        html = html.replace(tag, "<script>\n" + (source / name).read_text(encoding="utf-8") + "\n</script>")
    (OUT / "app.html").write_text(html, encoding="utf-8")


def main():
    _figure_style()
    figures = OUT / "figures"; figures.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    distillation = json.loads((OUT / "distillation_metrics.json").read_text(encoding="utf-8"))
    checks = json.loads((OUT / "checks.json").read_text(encoding="utf-8"))
    _metric_figure(metrics, figures)
    _two_ap_figure(figures)
    _l_shape_figure(figures)
    (OUT / "report.md").write_text(_report(metrics, distillation, checks), encoding="utf-8")
    _bundle_app()
    print(json.dumps({"report": "outputs/rfmap-next/report.md", "app": "outputs/rfmap-next/app.html",
                      "figures": ["metrics_comparison.png", "two_ap_experiment.png", "beta_l_shape_example.png"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
