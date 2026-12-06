"""最新版标准 / Beta 的固定 70/30 回顾性实测评估。

运行：.venv/bin/python -m rfmap.next_evaluate
输出：outputs/rfmap-next/。测试标签不参与标准参数拟合、Beta 校准或选参。
这是已检查过的数据上的回顾性留出，不再称为“从未查看的盲测”。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .next_model import (GRADE_NAMES, GRADE_THRESHOLDS, THIRD_VERSION_PRIOR, beta_predict,
                         distilled_predict, fit_standard, grade_index, idw_predict,
                         normalize_scene, standard_predict)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rfmap-next"
SEED = 20261206
FEW_SHOT_SEEDS = tuple(range(20))
K = 8


def _load_specs():
    sys.path.insert(0, str(ROOT / "wifimap-mvp"))
    from training.realdata import ROOM_SPECS, load_points, resolve_data_dir, to_canvas, transform_ap
    data_dir = resolve_data_dir(None)
    outlines = {}
    for room in ("room1", "room2"):
        with (data_dir.parent / f"{room}_outline.csv").open(encoding="utf-8-sig", newline="") as handle:
            outlines[room] = [[float(row["x_m"]), float(row["y_m"])]
                              for row in sorted(csv.DictReader(handle), key=lambda row: int(row["vertex_order"]))]
    scenes = {}
    for batch_id, spec in ROOM_SPECS.items():
        width, depth = float(spec["width_m"]), float(spec["depth_m"])
        points = to_canvas(load_points(data_dir / spec["file"]), width, spec["x_from_right"])
        ap = transform_ap(spec["ap"], width, spec["x_from_right"])
        scenes[batch_id] = normalize_scene({
            "room": {"width_m": width, "depth_m": depth, "outline": outlines[spec["room"]]},
            "ap": {"x": ap[0], "y": ap[1]},
            # 第四版的 RealScene 家具通道同样为 0；不伪造未核验家具几何。
            "walls": [], "furniture": [],
            "points": [{"x": p["x"], "y": p["y"], "rssi_dbm": p["rssi"]} for p in points],
        }, "standard", allow_outside_points=True)
        scenes[batch_id]["point_ids"] = [p["id"] for p in points]
        scenes[batch_id]["ap_status"] = spec["ap_status"]
        scenes[batch_id]["axis_status"] = spec["axis_status"]
    return scenes, data_dir


def _subset(scene, indices):
    result = dict(scene)
    result["points"] = [scene["points"][i] for i in indices]
    return result


def _split(scene, batch_index):
    n = len(scene["points"])
    indices = np.random.default_rng(SEED + batch_index * 1009).permutation(n)
    n_train = int(math.floor(n * .7))
    train = sorted(int(i) for i in indices[:n_train])
    test = sorted(int(i) for i in indices[n_train:])
    assert set(train).isdisjoint(test) and len(train) + len(test) == n
    return train, test


def _metrics(truths, predictions, majority_bin=None):
    truth = np.asarray(truths, dtype=float)
    pred = np.asarray(predictions, dtype=float)
    error = pred - truth
    actual, guessed = grade_index(truth), grade_index(pred)
    support = [int((actual == i).sum()) for i in range(5)]
    predicted = [int((guessed == i).sum()) for i in range(5)]
    confusion = [[int(((actual == i) & (guessed == j)).sum()) for j in range(5)] for i in range(5)]
    f1 = []
    for i in range(5):
        tp = confusion[i][i]
        if not support[i]:
            f1.append(None)
            continue
        precision = tp / predicted[i] if predicted[i] else 0
        recall = tp / support[i]
        f1.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    supported = [value for value, count in zip(f1, support) if count and value is not None]
    result = {"n": len(truth), "mae_db": float(np.abs(error).mean()),
              "rmse_db": float(np.sqrt((error ** 2).mean())),
              "accuracy": float((actual == guessed).mean()),
              "within_one_grade": float((np.abs(actual - guessed) <= 1).mean()),
              "two_grade_error_rate": float((np.abs(actual - guessed) >= 2).mean()),
              "ordinal_mae": float(np.abs(actual - guessed).mean()),
              "support": support, "predicted": predicted, "confusion": confusion,
              "macro_f1_supported": float(np.mean(supported)) if supported else None,
              "macro_f1_denominator": len(supported),
              "bias_db": float(error.mean())}
    if majority_bin is not None:
        result["majority_accuracy"] = support[majority_bin] / len(truth)
        result["accuracy_minus_majority_pp"] = 100 * (result["accuracy"] - result["majority_accuracy"])
    return result


def _majority(scene):
    counts = Counter(int(grade_index(p["rssi_dbm"])) for p in scene["points"])
    return max(range(5), key=lambda i: (counts[i], i))


def _grade_center(index):
    return (-85.0, -75.0, -65.0, -55.0, -45.0)[index]


def _predict(method, scene, train_scene, test_scene, model=None):
    x = np.array([p["x"] for p in test_scene["points"]])
    y = np.array([p["y"] for p in test_scene["points"]])
    if method == "standard":
        return standard_predict(test_scene, x, y, model)
    if method == "third_prior":
        return standard_predict(test_scene, x, y, THIRD_VERSION_PRIOR)
    if method == "beta":
        return beta_predict(train_scene, x, y)
    if method == "idw":
        return idw_predict(train_scene, x, y)
    raise KeyError(method)


def _round(value):
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return round(float(value), 6)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scenes, data_dir = _load_specs()
    split_payload = {"schema": "wifimap-next-split-v1", "seed": SEED,
                     "rule": "per batch seeded permutation; floor(70%) train; remainder sealed for this run",
                     "batches": {}}
    train_scenes, test_scenes, splits = {}, {}, {}
    for batch_index, (batch_id, scene) in enumerate(scenes.items()):
        train, test = _split(scene, batch_index)
        splits[batch_id] = (train, test)
        train_scenes[batch_id] = _subset(scene, train)
        test_scenes[batch_id] = _subset(scene, test)
        split_payload["batches"][batch_id] = {
            "total": len(scene["points"]), "train": len(train), "test": len(test),
            "train_ids": [scene["point_ids"][i] for i in train],
            "test_ids": [scene["point_ids"][i] for i in test],
            "train_xy": [[scene["points"][i]["x"], scene["points"][i]["y"]] for i in train],
            "test_xy": [[scene["points"][i]["x"], scene["points"][i]["y"]] for i in test],
        }
    model = fit_standard(list(train_scenes.values()))
    distilled_path = OUT / "distilled_model.json"
    distilled_model = json.loads(distilled_path.read_text(encoding="utf-8")) if distilled_path.exists() else None
    split_bytes = json.dumps(_round(split_payload), ensure_ascii=False, indent=2)
    (OUT / "split.json").write_text(split_bytes, encoding="utf-8")
    (OUT / "standard_model.json").write_text(json.dumps(_round(model), ensure_ascii=False, indent=2), encoding="utf-8")

    report = {"schema": "wifimap-next-metrics-v2", "protocol": "retrospective fixed 70/30 by batch; not a blind room",
              "grade_thresholds_dbm": list(GRADE_THRESHOLDS), "grade_names": list(GRADE_NAMES),
              "standard_model": model, "batches": {}, "few_shot": {"k": K, "seeds": list(FEW_SHOT_SEEDS)},
              "source_data_dir": str(data_dir), "furniture_channel": "empty in all four evaluated batches; not validated",
              "two_ap_experiment": {"batch_ids": ["room1_batch2", "room1_batch3"],
                                    "ap_labels_m": {"room1_batch2": [11, 12], "room1_batch3": [9, 0]},
                                    "note": "同一户型的两组 42 点；AP 标签与家具轴向仍待现场核对"},
              "distillation": {"enabled": distilled_model is not None, "real_labels_used": False,
                               "model_schema": distilled_model.get("schema") if distilled_model else None}}
    prediction_rows, few_rows = [], []
    pooled = {name: {"truth": [], "pred": [], "majority": []} for name in ("standard", "standard_leave_batch_out", "third_prior", "beta", "beta_distilled", "idw", "majority")}
    few_pooled = {name: {"truth": [], "pred": [], "majority": []} for name in ("beta", "beta_distilled", "idw", "majority")}

    for batch_id, scene in scenes.items():
        train_ids, test_ids = splits[batch_id]
        train, test = train_scenes[batch_id], test_scenes[batch_id]
        truths = [p["rssi_dbm"] for p in test["points"]]
        majority = _majority(train)
        other_train = [_subset(scenes[other], splits[other][0]) for other in scenes if other != batch_id]
        leave_model = fit_standard(other_train)
        methods = {
            "standard": _predict("standard", scene, train, test, model),
            "standard_leave_batch_out": _predict("standard", scene, train, test, leave_model),
            "third_prior": _predict("third_prior", scene, train, test),
            "beta": _predict("beta", scene, train, test),
            "idw": _predict("idw", scene, train, test),
            "majority": np.full(len(test["points"]), _grade_center(majority)),
        }
        if distilled_model is not None:
            methods["beta_distilled"] = distilled_predict(
                train, [p["x"] for p in test["points"]], [p["y"] for p in test["points"]], distilled_model)
        batch_result = {"train": len(train["points"]), "test": len(test["points"]), "methods": {}}
        for method, predictions in methods.items():
            batch_result["methods"][method] = _metrics(truths, predictions, majority)
            pooled[method]["truth"].extend(truths)
            pooled[method]["pred"].extend(np.asarray(predictions).tolist())
            pooled[method]["majority"].append(majority)
            for point, pred in zip(test["points"], predictions):
                prediction_rows.append({"batch": batch_id, "method": method, "x": point["x"], "y": point["y"],
                                        "truth_dbm": point["rssi_dbm"], "pred_dbm": float(pred),
                                        "error_db": float(pred - point["rssi_dbm"]),
                                        "true_grade": int(grade_index(point["rssi_dbm"])) + 1,
                                        "pred_grade": int(grade_index(pred)) + 1})
        few_result = {name: [] for name in ("beta", "beta_distilled", "idw", "majority")}
        for seed in FEW_SHOT_SEEDS:
            rng = np.random.default_rng(SEED + 50000 + seed * 97 + list(scenes).index(batch_id) * 1009)
            chosen = sorted(int(i) for i in rng.choice(len(train["points"]), size=min(K, len(train["points"])), replace=False))
            few_train = _subset(train, chosen)
            few_methods = {"beta": beta_predict(few_train, [p["x"] for p in test["points"]], [p["y"] for p in test["points"]]),
                           "idw": idw_predict(few_train, [p["x"] for p in test["points"]], [p["y"] for p in test["points"]]),
                           "majority": np.full(len(test["points"]), _grade_center(_majority(few_train)))}
            if distilled_model is not None:
                few_methods["beta_distilled"] = distilled_predict(
                    few_train, [p["x"] for p in test["points"]], [p["y"] for p in test["points"]], distilled_model)
            for method, predictions in few_methods.items():
                few_majority = _majority(few_train)
                few_result[method].append(_metrics(truths, predictions, few_majority))
                few_pooled[method]["truth"].extend(truths)
                few_pooled[method]["pred"].extend(np.asarray(predictions).tolist())
                few_pooled[method]["majority"].append(few_majority)
                for point, pred in zip(test["points"], predictions):
                    few_rows.append({"batch": batch_id, "seed": seed, "method": method, "visible_ids": ";".join(str(train["point_ids"][i]) for i in chosen),
                                     "x": point["x"], "y": point["y"], "truth_dbm": point["rssi_dbm"],
                                     "pred_dbm": float(pred), "error_db": float(pred - point["rssi_dbm"]),
                                     "true_grade": int(grade_index(point["rssi_dbm"])) + 1,
                                     "pred_grade": int(grade_index(pred)) + 1})
        batch_result["few_shot_k8"] = {}
        for method, summaries in few_result.items():
            if not summaries:
                continue
            batch_result["few_shot_k8"][method] = {
                "mae_db_mean": float(np.mean([s["mae_db"] for s in summaries])),
                "mae_db_std": float(np.std([s["mae_db"] for s in summaries])),
                "rmse_db_mean": float(np.mean([s["rmse_db"] for s in summaries])),
                "accuracy_mean": float(np.mean([s["accuracy"] for s in summaries])),
                "accuracy_std": float(np.std([s["accuracy"] for s in summaries])),
                "macro_f1_supported_mean": float(np.mean([s["macro_f1_supported"] for s in summaries])) if summaries[0]["macro_f1_supported"] is not None else None,
                "support": summaries[0]["support"],
            }
        report["batches"][batch_id] = batch_result
        print(f"{batch_id}: {len(train_ids)}/{len(test_ids)}; standard={batch_result['methods']['standard']['mae_db']:.3f}; "
              f"Beta70={batch_result['methods']['beta']['mae_db']:.3f}; "
              f"Beta8={batch_result['few_shot_k8']['beta']['mae_db_mean']:.3f} dB", flush=True)

    report["overall"] = {}
    for method, values in pooled.items():
        if not values["truth"]:
            continue
        majority = Counter(values["majority"]).most_common(1)[0][0]
        report["overall"][method] = _metrics(values["truth"], values["pred"], majority)
    report["few_shot_overall_pooled"] = {}
    for method, values in few_pooled.items():
        if not values["truth"]:
            continue
        majority = Counter(values["majority"]).most_common(1)[0][0]
        report["few_shot_overall_pooled"][method] = _metrics(values["truth"], values["pred"], majority)
    report["total_train"] = sum(len(v[0]) for v in splits.values())
    report["total_test"] = sum(len(v[1]) for v in splits.values())
    training_grades = [int(grade_index(p["rssi_dbm"])) for scene in train_scenes.values() for p in scene["points"]]
    global_majority = Counter(training_grades).most_common(1)[0][0]
    report["quality_sensitivity"] = {"rule": "仅排除已有质量报告标记的 room1_batch2 -9 dBm 异常点；主结果仍保留", "methods": {}}
    for method in ("standard", "standard_leave_batch_out", "beta", "beta_distilled", "idw"):
        rows = [row for row in prediction_rows if row["method"] == method]
        kept = [row for row in rows if not (row["batch"] == "room1_batch2" and row["truth_dbm"] > -20)]
        if kept and len(kept) != len(rows):
            report["quality_sensitivity"]["methods"][method] = _metrics(
                [row["truth_dbm"] for row in kept], [row["pred_dbm"] for row in kept], global_majority)
            report["quality_sensitivity"]["methods"][method]["excluded_points"] = len(rows) - len(kept)
    report["limitations"] = [
        "四批数据均已在此前版本反复查看，本次是回顾性固定留出，不是新采盲测。",
        "canonical 五档为 -80/-70/-60/-50 dBm；与第四版旧阈值的结果不可直接比较。",
        "75 个外测点全部落在非常好档，低四档没有外测支持，不能宣称完整五档能力已验证。",
        "四个评估批次的家具几何通道均为空；家具可编辑不等于家具衰减已验证。",
        "两 AP 实验是 room1_batch2/3 各 42 点；根目录工作簿1.xlsx 对应 room2 的 23 点，另一 AP 坐标备注没有第二张 RSSI 矩阵。",
        "蒸馏数据全部为合成场景；其分数不能替代这里的真实隐藏点结果。",
        "RSSI 档位不等于吞吐量、时延或实际网速。",
    ]
    (OUT / "metrics.json").write_text(json.dumps(_round(report), ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(OUT / "predictions.csv", prediction_rows)
    _write_csv(OUT / "few_shot_predictions.csv", few_rows)
    web = ROOT / "wifimap-next"
    (web / "standard_model.js").write_text(
        "window.RFMAP_STANDARD_MODEL=" + json.dumps(_round(model), ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    evaluation = {"schema": "wifimap-next-web-metrics-v2", "standard": report["overall"]["standard"],
                  "standard_leave_batch_out": report["overall"]["standard_leave_batch_out"],
                  "beta70": report["overall"]["beta"], "beta8": report["few_shot_overall_pooled"]["beta"],
                  "idw8": report["few_shot_overall_pooled"]["idw"],
                  "support": report["overall"]["standard"]["support"],
                  "total_train": report["total_train"], "total_test": report["total_test"]}
    if "beta_distilled" in report["overall"]:
        evaluation["beta_distilled70"] = report["overall"]["beta_distilled"]
        evaluation["beta_distilled8"] = report["few_shot_overall_pooled"]["beta_distilled"]
    (web / "evaluation.js").write_text(
        "window.RFMAP_EVALUATION=" + json.dumps(_round(evaluation), ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(json.dumps({"out": str(OUT), "train": report["total_train"], "test": report["total_test"],
                      "overall_standard": _round(report["overall"]["standard"]),
                      "overall_beta8": _round(report["few_shot_overall_pooled"]["beta"])}, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
