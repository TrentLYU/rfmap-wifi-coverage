# -*- coding: utf-8 -*-
"""Fair 42 / 69 / 29 comparison on room1_batch1.

For each repeat (5 random splits):
* input  : 42 measured points (the "measured budget" for zero-shot methods)
* adapt  : 69 measured points used for adaptation / IDW-111
* outer  : 29 measured points used only for scoring

Methods compared on the same 29 outer points:
1. IDW with the 42 input points;
2. v1 U-Net zero-shot with the same 42 input points;
3. v1 U-Net adapted with the 69 adaptation points (early stopping on a split
   of those 69 points, outer points never seen);
4. IDW with all 111 measured points (42 input + 69 adaptation).

Run from the repository root:

    python -m training.fair_compare --checkpoint training/runs/v1/best_model.pth
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import torch

from .eval_utils import bucket_rows, idw_predict_points, metrics
from .realdata import PROJECT_ROOT, ROOM_SPECS, build_scene, cell_of, resolve_data_dir
from .synthetic import RSSI_MAX, RSSI_MIN
from .unet import UNet, masked_l1

RSSI_SPAN = RSSI_MAX - RSSI_MIN


def split_three(n_points: int, seed: int, n_input: int, n_adapt: int):
    order = list(range(n_points))
    random.Random(seed).shuffle(order)
    input_ids = sorted(order[:n_input])
    adapt_ids = sorted(order[n_input:n_input + n_adapt])
    outer_ids = sorted(order[n_input + n_adapt:])
    return input_ids, adapt_ids, outer_ids


def cell_mask_for_ids(scene, ids):
    grid = int(scene.inputs.shape[-1])
    mask = torch.zeros(grid, grid, dtype=torch.float32)
    lookup = set(ids)
    for point in scene.labels:
        if point["id"] not in lookup:
            continue
        row, col = cell_of(point, scene.meta["width_m"], scene.meta["depth_m"], grid)
        mask[row, col] = 1.0
    return mask


def points_for_ids(scene, ids):
    lookup = set(ids)
    return [point for point in scene.labels if point["id"] in lookup]


def unet_errors(model, scene, points):
    model.eval()
    with torch.no_grad():
        prediction = model(scene.inputs.unsqueeze(0))[0, 0]
    grid = int(prediction.shape[0])
    errors = []
    rows = []
    for point in points:
        row, col = cell_of(point, scene.meta["width_m"], scene.meta["depth_m"], grid)
        predicted = RSSI_MIN + float(prediction[row, col]) * RSSI_SPAN
        errors.append(predicted - point["rssi"])
        rows.append({"id": point["id"], "x": point["x"], "y": point["y"], "truth": point["rssi"], "pred": predicted, "error": predicted - point["rssi"]})
    return errors, rows


def idw_errors(scene, input_points, points, at_cell_center=True):
    grid = int(scene.inputs.shape[-1])
    width = scene.meta["width_m"]
    depth = scene.meta["depth_m"]
    queries = []
    for point in points:
        if at_cell_center:
            row, col = cell_of(point, width, depth, grid)
            queries.append({"x": (col + 0.5) / grid * width, "y": (row + 0.5) / grid * depth})
        else:
            queries.append({"x": point["x"], "y": point["y"]})
    predictions = idw_predict_points(input_points, queries)
    errors = [predicted - point["rssi"] for point, predicted in zip(points, predictions)]
    rows = [
        {"id": point["id"], "x": point["x"], "y": point["y"], "truth": point["rssi"], "pred": predicted, "error": predicted - point["rssi"]}
        for point, predicted in zip(points, predictions)
    ]
    return errors, rows


def split_adapt_ids(adapt_ids, seed: int, train_fraction: float = 0.7):
    """Random (not CSV-order) split of the adaptation IDs for early stopping."""
    order = list(adapt_ids)
    random.Random(seed).shuffle(order)
    cut = int(round(len(order) * train_fraction))
    return order[:cut], order[cut:]


def finetune(model, scene, train_ids, val_ids, steps, lr, patience=3, eval_every=20):
    student = copy.deepcopy(model)
    train_mask = cell_mask_for_ids(scene, train_ids).unsqueeze(0)
    val_mask = cell_mask_for_ids(scene, val_ids).unsqueeze(0)
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    inputs = scene.inputs.unsqueeze(0)
    target = scene.target.unsqueeze(0)

    student.eval()
    with torch.no_grad():
        best_val = float(masked_l1(student(inputs), target, val_mask)) * RSSI_SPAN
    best_state = copy.deepcopy(student.state_dict())
    bad = 0
    actual_steps = 0
    for step in range(1, steps + 1):
        student.train()
        optimizer.zero_grad()
        loss = masked_l1(student(inputs), target, train_mask)
        loss.backward()
        optimizer.step()
        actual_steps = step
        if step % eval_every == 0 or step == steps:
            student.eval()
            with torch.no_grad():
                prediction = student(inputs)
            with torch.no_grad():
                val_loss = masked_l1(prediction, target, val_mask)
            val = float(val_loss) * RSSI_SPAN
            if val < best_val:
                best_val = val
                best_state = copy.deepcopy(student.state_dict())
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
    student.load_state_dict(best_state)
    return student, actual_steps, best_val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=str(PROJECT_ROOT / "training" / "runs" / "v1" / "best_model.pth"),
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = UNet(in_channels=config["in_channels"], base=config["base"])
    model.load_state_dict(checkpoint["model"])
    model.eval()

    batch_id = "room1_batch1"
    spec = ROOM_SPECS[batch_id]
    n_points = None
    results = {"idw42": [], "unet42": [], "unet_adapt": [], "idw111": [], "folds": []}
    for repeat in range(args.repeats):
        scene_full = build_scene(batch_id, data_dir, seed=repeat)
        n_points = len(scene_full.labels) + len(scene_full.input_points)
        n_input = int(round(n_points * 0.30))
        n_outer = int(round(n_points * 0.21))
        n_adapt = n_points - n_input - n_outer
        input_ids, adapt_ids, outer_ids = split_three(n_points, seed=repeat, n_input=n_input, n_adapt=n_adapt)
        scene = build_scene(
            batch_id,
            data_dir,
            split={"input_ids": input_ids, "label_ids": adapt_ids + outer_ids},
        )
        outer_points = points_for_ids(scene, outer_ids)
        adapt_points = points_for_ids(scene, adapt_ids)
        if len(outer_points) != n_outer or len(adapt_points) != n_adapt:
            raise RuntimeError("split lost points (cell collision)")

        idw42_errors, idw42_rows = idw_errors(scene, scene.input_points, outer_points)
        unet42_errors, unet42_rows = unet_errors(model, scene, outer_points)
        idw111_errors, idw111_rows = idw_errors(scene, scene.input_points + adapt_points, outer_points)

        adapt_train, adapt_val = split_adapt_ids(adapt_ids, seed=900 + repeat)
        student, steps, best_val = finetune(
            model, scene, adapt_train, adapt_val, steps=args.steps, lr=args.lr
        )
        adapted_errors, adapted_rows = unet_errors(student, scene, outer_points)

        row = {
            "repeat": repeat,
            "n_input": len(scene.input_points),
            "n_adapt": len(adapt_points),
            "n_outer": len(outer_points),
            "idw42_mae": metrics(idw42_errors)["mae_db"],
            "unet42_mae": metrics(unet42_errors)["mae_db"],
            "unet_adapt_mae": metrics(adapted_errors)["mae_db"],
            "idw111_mae": metrics(idw111_errors)["mae_db"],
            "adapt_steps": steps,
            "adapt_val_mae": round(best_val, 3),
            "splits": {
                "input_ids": input_ids,
                "adapt_ids": adapt_ids,
                "outer_ids": outer_ids,
                "adapt_train_ids": adapt_train,
                "adapt_val_ids": adapt_val,
                "validation_mode": "random_inside_adapt_set",
            },
            "predictions": {
                "idw42": idw42_rows,
                "unet42": unet42_rows,
                "unet_adapt": adapted_rows,
                "idw111": idw111_rows,
            },
            "buckets": {
                "idw42": bucket_rows(idw42_rows, scene.input_points),
                "unet42": bucket_rows(unet42_rows, scene.input_points),
                "unet_adapt": bucket_rows(adapted_rows, scene.input_points),
                "idw111": bucket_rows(idw111_rows, scene.input_points + adapt_points),
            },
        }
        results["folds"].append(row)
        for key in ("idw42", "unet42", "unet_adapt", "idw111"):
            results[key].append(row[f"{key}_mae"])
        print(
            f"repeat {repeat}: input={row['n_input']} adapt={row['n_adapt']} outer={row['n_outer']} | "
            f"IDW42={row['idw42_mae']:.2f} UNet42={row['unet42_mae']:.2f} "
            f"UNet+69={row['unet_adapt_mae']:.2f} IDW111={row['idw111_mae']:.2f}"
        )

    summary = {}
    for key in ("idw42", "unet42", "unet_adapt", "idw111"):
        values = results[key]
        mean = sum(values) / len(values)
        std = (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5
        summary[key] = {"mae_db": round(mean, 4), "mae_db_std": round(std, 4)}
    summary["paired"] = {
        "unet42_minus_idw42": round(
            sum(a - b for a, b in zip(results["unet42"], results["idw42"])) / len(results["unet42"]), 4
        ),
        "unet_adapt_minus_idw111": round(
            sum(a - b for a, b in zip(results["unet_adapt"], results["idw111"])) / len(results["unet_adapt"]), 4
        ),
        "unet_adapt_minus_unet42": round(
            sum(a - b for a, b in zip(results["unet_adapt"], results["unet42"])) / len(results["unet_adapt"]), 4
        ),
    }
    summary["folds"] = results["folds"]
    summary["buckets"] = {}
    for method in ("idw42", "unet42", "unet_adapt", "idw111"):
        labels = [bucket["bucket"] for bucket in results["folds"][0]["buckets"][method]]
        aggregated = []
        for index, label in enumerate(labels):
            maes = []
            counts = []
            for fold in results["folds"]:
                bucket = fold["buckets"][method][index]
                if bucket["mae_db"] is not None:
                    maes.append(bucket["mae_db"])
                    counts.append(bucket["n"])
            aggregated.append(
                {
                    "bucket": label,
                    "mae_db": round(sum(maes) / len(maes), 3) if maes else None,
                    "n_mean": round(sum(counts) / len(counts), 1) if counts else 0,
                }
            )
        summary["buckets"][method] = aggregated
    summary["config"] = {
        "batch": batch_id,
        "room": spec["room"],
        "checkpoint": str(args.checkpoint),
        "data_dir": str(data_dir),
        "repeats": args.repeats,
        "steps": args.steps,
        "lr": args.lr,
        "note": "outer 29 points never used for training or early stopping",
    }
    print("\nsummary:")
    for key in ("idw42", "unet42", "unet_adapt", "idw111"):
        print(f"  {key:12s} {summary[key]['mae_db']:.2f} ± {summary[key]['mae_db_std']:.2f} dB")
    print(f"  paired: {json.dumps(summary['paired'])}")
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"written -> {args.out}")


if __name__ == "__main__":
    main()
