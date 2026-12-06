"""Beta 的可复现合成教师蒸馏；不读取任何真实 30% 隐藏标签。

运行：.venv/bin/python -m rfmap.next_distill
教师参考公开的对数距离、墙体/材质衰减与空间扰动先验；输出仅是合成数据。
"""
from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from .next_model import (DISTILL_FEATURES, FURNITURE, beta_predict, distill_features,
                         grade_index, idw_predict, normalize_scene, point_in_polygon,
                         standard_predict)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rfmap-next"
SEED = 20261207
WALL_LOSSES = (3.0, 4.0, 6.0, 9.0, 15.0)  # 公开模拟器中的常见材质量级


def _random_inside(rng, outline, width, depth, count):
    points = []
    while len(points) < count:
        x, y = float(rng.uniform(0, width)), float(rng.uniform(0, depth))
        if not bool(point_in_polygon(x, y, outline)):
            continue
        if any(np.hypot(x - px, y - py) < 0.3 for px, py in points):
            continue
        points.append((x, y))
    return points


def make_scene(seed):
    """生成矩形/L 形、随机 AP、墙体和家具；返回学生场景与教师真值函数。"""
    rng = np.random.default_rng(seed)
    width, depth = float(rng.uniform(5, 16)), float(rng.uniform(5, 13))
    if rng.random() < 0.55:
        cut_w, cut_d = width * float(rng.uniform(.22, .42)), depth * float(rng.uniform(.22, .42))
        outline = [[0, 0], [width, 0], [width, depth - cut_d],
                   [width - cut_w, depth - cut_d], [width - cut_w, depth], [0, depth]]
    else:
        outline = [[0, 0], [width, 0], [width, depth], [0, depth]]
    ap_xy = _random_inside(rng, outline, width, depth, 1)[0]
    walls = []
    for index in range(int(rng.integers(1, 4))):
        horizontal = bool(rng.integers(0, 2))
        length = (width if horizontal else depth) * float(rng.uniform(.25, .65))
        walls.append({"kind": "wall", "name": "墙体", "x": float(rng.uniform(.2 * width, .8 * width)),
                      "y": float(rng.uniform(.2 * depth, .8 * depth)),
                      "w": length if horizontal else .12, "h": .12 if horizontal else length,
                      "angle_deg": 0.0, "shape": "rect", "loss_db": float(rng.choice(WALL_LOSSES))})
    furniture = []
    kinds = [key for key in FURNITURE if key != "plant"]
    for index in range(int(rng.integers(2, 8))):
        kind = str(rng.choice(kinds))
        spec = FURNITURE[kind]
        furniture.append({"kind": kind, "name": spec["label"], "x": float(rng.uniform(0, width)),
                          "y": float(rng.uniform(0, depth)), "w": spec["w"], "h": spec["h"],
                          "angle_deg": float(rng.choice((0, 90, 180, 270))), "shape": "rect",
                          "loss_db": spec["loss_db"]})
    scene = normalize_scene({"room": {"width_m": width, "depth_m": depth, "outline": outline},
                             "ap": {"x": ap_xy[0], "y": ap_xy[1]}, "walls": walls,
                             "furniture": furniture, "points": []}, "standard")
    coordinates = _random_inside(rng, outline, width, depth, 32)
    teacher = deepcopy(scene)
    for obj in teacher["walls"]:
        obj["loss_db"] *= float(rng.uniform(.75, 1.35))
    for obj in teacher["furniture"]:
        obj["loss_db"] *= float(rng.uniform(.4, 1.8))
    model = {"rssi_1m_dbm": float(rng.uniform(-45, -28)),
             "path_loss_exponent": float(rng.uniform(2.0, 4.5))}
    wave = (float(rng.uniform(.5, 1.8)), float(rng.uniform(.5, 1.8)),
            float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28)),
            float(rng.uniform(.8, 2.5)))

    def truth(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        base = standard_predict(teacher, x, y, model)
        spatial = wave[4] * np.sin(wave[0] * x + wave[2]) * np.cos(wave[1] * y + wave[3])
        noise = rng.normal(0, .8, size=x.shape)
        return base + spatial + noise

    return scene, coordinates, truth


def _metrics(truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    error = prediction - truth
    return {"n": int(truth.size), "mae_db": float(np.mean(np.abs(error))),
            "rmse_db": float(np.sqrt(np.mean(error ** 2))),
            "accuracy": float(np.mean(grade_index(truth) == grade_index(prediction)))}


def build(scenes=200, seed=SEED):
    if scenes < 20:
        raise ValueError("至少需要 20 个合成场景")
    OUT.mkdir(parents=True, exist_ok=True)
    features, targets, rows = [], [], []
    test_truth, test_beta, test_distilled = [], [], []
    split_at = int(scenes * .8)
    # 先训练一个临时零修正模型得到特征，再统一拟合；测试场景完全不参与权重估计。
    pending = []
    for index in range(scenes):
        scene, coordinates, truth_fn = make_scene(seed + index * 101)
        anchors = [{"x": x, "y": y, "rssi_dbm": float(value)}
                   for (x, y), value in zip(coordinates[:8], truth_fn(*np.array(coordinates[:8]).T))]
        scene["points"] = anchors
        query = np.array(coordinates[8:])
        x, y = query.T
        truth = np.asarray(truth_fn(x, y))
        beta = np.asarray(beta_predict(scene, x, y))
        raw = np.asarray(idw_predict(scene, x, y))
        feat = np.asarray(distill_features(scene, x, y))
        split = "train" if index < split_at else "test"
        pending.append((split, feat, (truth - beta) / 20, truth, beta))
        for row_index in range(len(x)):
            rows.append({"scene_id": f"synthetic_{index:04d}", "split": split,
                         "x_m": x[row_index], "y_m": y[row_index],
                         "teacher_rssi_dbm": truth[row_index], "beta_rssi_dbm": beta[row_index],
                         "idw_rssi_dbm": raw[row_index],
                         "target_correction_db": truth[row_index] - beta[row_index]})
    for split, feat, target, truth, beta in pending:
        if split == "train":
            features.append(feat)
            targets.append(target)
    x_train = np.concatenate(features)
    y_train = np.concatenate(targets)
    ridge = 8.0
    penalty = np.eye(x_train.shape[1]) * ridge
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ y_train)
    for split, feat, target, truth, beta in pending:
        if split != "test":
            continue
        correction = np.clip(20 * (feat @ weights), -15, 15)
        test_truth.extend(truth.tolist())
        test_beta.extend(beta.tolist())
        test_distilled.extend((beta + correction).tolist())
    metrics = {"schema": "wifimap-distillation-metrics-v1", "data_kind": "synthetic_only",
               "seed": seed, "scenes": scenes, "train_scenes": split_at,
               "test_scenes": scenes - split_at, "anchors_per_scene": 8,
               "queries_per_scene": 24, "beta": _metrics(test_truth, test_beta),
               "distilled": _metrics(test_truth, test_distilled),
               "real_world_claim": "无；真实结果由 next_evaluate.py 单独计算"}
    model = {"schema": "wifimap-distilled-residual-v1", "features": list(DISTILL_FEATURES),
             "weights": weights.tolist(), "max_correction_db": 15.0, "ridge": ridge,
             "seed": seed, "training_scenes": split_at, "teacher": "local reproducible synthetic physics + spatial fading",
             "public_prior": "https://github.com/nevva/wifi-simulator @ 8572af693f9752ffe6c9abc7cb26ff866515ecd7 (MIT)",
             "real_labels_used": False, "synthetic_test": metrics["distilled"]}
    (OUT / "distilled_model.json").write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "distillation_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "distillation_samples.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    js = "window.RFMAP_DISTILLED_MODEL=" + json.dumps(model, ensure_ascii=False, separators=(",", ":")) + ";\n"
    (ROOT / "wifimap-next/distilled_model.js").write_text(js, encoding="utf-8")
    return {"model": model, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    result = build(args.scenes, args.seed)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
