# -*- coding: utf-8 -*-
"""IDW baseline on the same real-data reconstruction splits as the U-Net.

Run from the repository root:

    python -m training.baseline
"""

from __future__ import annotations

import argparse
import json

import torch

from .realdata import ROOM_SPECS, build_scene, resolve_data_dir
from .synthetic import RSSI_MAX, RSSI_MIN

RSSI_SPAN = RSSI_MAX - RSSI_MIN


def idw_predict(scene, power: float = 2.0):
    sparse = scene.inputs[4]
    mask = scene.inputs[5]
    input_cells = torch.nonzero(mask > 0.5, as_tuple=False).float()
    input_values = sparse[mask > 0.5]
    target_cells = torch.nonzero(scene.target_mask[0] > 0.5, as_tuple=False).float()
    if len(input_cells) == 0 or len(target_cells) == 0:
        return None
    delta = target_cells.unsqueeze(1) - input_cells.unsqueeze(0)
    distance2 = (delta ** 2).sum(dim=2).clamp(min=1e-6)
    weights = 1.0 / distance2 ** (power / 2.0)
    prediction = (weights * input_values.unsqueeze(0)).sum(dim=1) / weights.sum(dim=1)
    truth = scene.target[0][scene.target_mask[0] > 0.5]
    mae = float((prediction - truth).abs().mean() * RSSI_SPAN)
    rmse = float(torch.sqrt(((prediction - truth) ** 2).mean()) * RSSI_SPAN)
    return mae, rmse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--power", type=float, default=2.0)
    args = parser.parse_args()
    data_dir = resolve_data_dir(args.data_dir)
    report = {}
    print(f"data dir: {data_dir}")
    for batch_id in ROOM_SPECS:
        maes = []
        rmses = []
        counts = None
        for seed in range(args.runs):
            scene = build_scene(
                batch_id, data_dir, input_fraction=0.3, seed=seed, legacy_ap=False
            )
            counts = (scene.meta["input_points"], scene.meta["label_points"])
            result = idw_predict(scene, power=args.power)
            if result:
                maes.append(result[0])
                rmses.append(result[1])
        mean = sum(maes) / len(maes)
        std = (sum((x - mean) ** 2 for x in maes) / len(maes)) ** 0.5
        report[batch_id] = {
            "grid_idw_mae_db": round(mean, 3),
            "grid_idw_mae_db_std": round(std, 3),
            "grid_idw_rmse_db": round(sum(rmses) / len(rmses), 3),
            "input_points": counts[0],
            "label_points": counts[1],
            "runs": len(maes),
        }
        print(
            f"{batch_id}: grid IDW MAE={mean:.2f}±{std:.2f} dB  "
            f"RMSE={sum(rmses)/len(rmses):.2f} dB  ({counts[0]} input / {counts[1]} labels)"
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
