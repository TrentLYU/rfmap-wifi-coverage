# -*- coding: utf-8 -*-
"""IDW-residual U-Net: 8th input channel + zero-initialised linear residual head.

The model predicts ``IDW_prefill + residual``.  At initialisation the residual
head is exactly zero, so the model output equals the same IDW grid used as the
8th channel.  The first adaptation stage freezes the encoder/decoder and
BatchNorm statistics and trains only the 1x1 output head.

Run from the repository root:

    python -m training.residual_compare --checkpoint training/runs/v1/best_model.pth
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from .binning import bin_index, bin_metrics
from .eval_utils import metrics
from .fair_compare import idw_errors, points_for_ids, split_three, unet_errors
from .realdata import PROJECT_ROOT, ROOM_SPECS, build_scene, resolve_data_dir
from .synthetic import CHANNELS, RSSI_MAX, RSSI_MIN
from .unet import UNet, masked_l1

RSSI_SPAN = RSSI_MAX - RSSI_MIN


def build_residual_model(checkpoint_path: Path, in_channels: int = 8, base_channel: int | None = None):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = UNet(
        in_channels=in_channels,
        base=config["base"],
        residual=True,
        base_channel=in_channels - 1 if base_channel is None else base_channel,
    )
    old_state = checkpoint["model"]
    new_state = model.state_dict()
    for key, value in old_state.items():
        if key.startswith("head."):
            # The 7-channel head must not overwrite the zero-initialised residual head.
            continue
        if key == "enc1.block.0.weight":
            old_channels = value.shape[1]
            new_state[key][:, :old_channels] = value
            # Give the new input channels a non-zero start by copying a related
            # source channel: IDW <- sparse RSSI (4), physical <- distance (3).
            source_channels = [4] if in_channels == 8 else [4, 3]
            for index, source in enumerate(source_channels, start=old_channels):
                if index < in_channels:
                    new_state[key][:, index] = value[:, source] * 0.5
            for index in range(old_channels + len(source_channels), in_channels):
                new_state[key][:, index] = 0.0
        else:
            new_state[key] = value
    model.load_state_dict(new_state)
    for parameter in (model.head.weight, model.head.bias):
        torch.nn.init.zeros_(parameter)
    return model, checkpoint["config"]


def build_residual_config(base_config, in_channels: int = 8, base_mode: str = "idw"):
    channels = list(CHANNELS) + ["idw_prefill"]
    if in_channels == 9:
        channels.append("physical_base")
    return {
        "arch": "unet",
        "version": "unet9_idw_physical_residual_v1" if in_channels == 9 else "unet8_idw_residual_v1",
        "in_channels": in_channels,
        "base_channel": in_channels - 1,
        "base_mode": base_mode,
        "base": base_config.get("base", 16),
        "grid": base_config.get("grid", 64),
        "channels": channels,
        "rssi_min": RSSI_MIN,
        "rssi_max": RSSI_MAX,
        "normalization": "(rssi - rssi_min) / (rssi_max - rssi_min)",
        "output": "base_channel + residual (no sigmoid)",
        "head_init": "zero",
    }


def freeze_backbone(model):
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.head.weight.requires_grad = True
    model.head.bias.requires_grad = True
    model.eval()  # BatchNorm running statistics stay frozen


def train_head(model, scene, train_ids, val_ids, steps, lr, patience=5, eval_every=20):
    from .fair_compare import cell_mask_for_ids

    train_mask = cell_mask_for_ids(scene, train_ids).unsqueeze(0)
    val_mask = cell_mask_for_ids(scene, val_ids).unsqueeze(0)
    optimizer = torch.optim.Adam([model.head.weight, model.head.bias], lr=lr)
    inputs = scene.inputs.unsqueeze(0)
    target = scene.target.unsqueeze(0)
    model.eval()
    with torch.no_grad():
        best_val = float(masked_l1(model(inputs), target, val_mask)) * RSSI_SPAN
    initial_val = best_val
    best_step = 0
    best_state = copy.deepcopy(model.head.state_dict())
    bad = 0
    actual_steps = 0
    for step in range(1, steps + 1):
        model.eval()
        optimizer.zero_grad()
        loss = masked_l1(model(inputs), target, train_mask)
        loss.backward()
        optimizer.step()
        actual_steps = step
        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                val = float(masked_l1(model(inputs), target, val_mask)) * RSSI_SPAN
            if val < best_val:
                best_val = val
                best_step = step
                best_state = copy.deepcopy(model.head.state_dict())
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
    model.head.load_state_dict(best_state)
    model.eval()
    return model, actual_steps, best_val, best_step, initial_val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=str(PROJECT_ROOT / "training" / "runs" / "v1" / "best_model.pth"),
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default=None)
    parser.add_argument("--fair-json", default=None)
    parser.add_argument("--base-mode", default="idw", choices=("idw", "path_residual", "idw_physical"))
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    in_channels = 9 if args.base_mode == "idw_physical" else 8
    base_channel = in_channels - 1
    base_model, base_config = build_residual_model(Path(args.checkpoint), in_channels, base_channel)
    out_dir = Path(args.out).parent if args.out else PROJECT_ROOT / "training"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_point_rows = []
    torch.save(
        {"model": base_model.state_dict(), "config": build_residual_config(base_config, in_channels, args.base_mode)},
        out_dir / "residual_zero.pth",
    )
    batch_id = "room1_batch1"
    spec = ROOM_SPECS[batch_id]

    fair = {}
    if args.fair_json and Path(args.fair_json).exists():
        fair = json.loads(Path(args.fair_json).read_text(encoding="utf-8"))

    results = {"idw42": [], "idw111": [], "residual_adapt": [], "plain_adapt": [], "folds": []}
    for repeat in range(args.repeats):
        probe = build_scene(batch_id, data_dir, seed=repeat)
        n_points = len(probe.labels) + len(probe.input_points)
        n_input = int(round(n_points * 0.30))
        n_outer = int(round(n_points * 0.21))
        n_adapt = n_points - n_input - n_outer
        input_ids, adapt_ids, outer_ids = split_three(
            n_points, seed=repeat, n_input=n_input, n_adapt=n_adapt
        )
        scene = build_scene(
            batch_id,
            data_dir,
            split={"input_ids": input_ids, "label_ids": adapt_ids + outer_ids},
            add_idw=True,
            base_mode=args.base_mode,
        )
        outer_points = points_for_ids(scene, outer_ids)
        adapt_points = points_for_ids(scene, adapt_ids)

        idw42_errors, idw42_rows = idw_errors(scene, scene.input_points, outer_points)
        idw111_errors, idw111_rows = idw_errors(scene, scene.input_points + adapt_points, outer_points)

        model = copy.deepcopy(base_model)
        freeze_backbone(model)
        from .fair_compare import split_adapt_ids
        adapt_train, adapt_val = split_adapt_ids(adapt_ids, seed=900 + repeat)
        model, steps, best_val, best_step, initial_val = train_head(
            model, scene, adapt_train, adapt_val, steps=args.steps, lr=args.lr
        )
        residual_errors, residual_rows = unet_errors(model, scene, outer_points)
        torch.save(
            {"model": model.state_dict(), "config": build_residual_config(base_config, in_channels, args.base_mode)},
            out_dir / f"residual_fold{repeat}.pth",
        )
        for method, rows in (
            ("idw42", idw42_rows),
            ("idw111", idw111_rows),
            ("residual", residual_rows),
        ):
            for item in rows:
                per_point_rows.append(
                    {
                        "repeat": repeat,
                        "method": method,
                        "point_id": item["id"],
                        "truth_dbm": round(item["truth"], 4),
                        "pred_dbm": round(item["pred"], 4),
                        "error_db": round(item["error"], 4),
                        "true_bin": bin_index(item["truth"]),
                        "pred_bin": bin_index(item["pred"]),
                    }
                )

        plain_adapt = None
        if fair.get("folds") and repeat < len(fair["folds"]):
            plain_adapt = fair["folds"][repeat]["unet_adapt_mae"]

        row = {
            "repeat": repeat,
            "n_input": len(scene.input_points),
            "n_adapt": len(adapt_points),
            "n_outer": len(outer_points),
            "idw42_mae": metrics(idw42_errors)["mae_db"],
            "idw111_mae": metrics(idw111_errors)["mae_db"],
            "residual_adapt_mae": metrics(residual_errors)["mae_db"],
            "plain_adapt_mae": plain_adapt,
            "idw42_bin_accuracy": bin_metrics([r["truth"] for r in idw42_rows], [r["pred"] for r in idw42_rows])["accuracy"],
            "idw111_bin_accuracy": bin_metrics([r["truth"] for r in idw111_rows], [r["pred"] for r in idw111_rows])["accuracy"],
            "residual_bin_accuracy": bin_metrics([r["truth"] for r in residual_rows], [r["pred"] for r in residual_rows])["accuracy"],
            "steps": steps,
            "best_step": best_step,
            "initial_val_mae": round(initial_val, 3),
            "val_mae": round(best_val, 3),
            "validation_mode": "random_inside_adapt_set",
        }
        results["folds"].append(row)
        results["idw42"].append(row["idw42_mae"])
        results["idw111"].append(row["idw111_mae"])
        results["residual_adapt"].append(row["residual_adapt_mae"])
        if plain_adapt is not None:
            results["plain_adapt"].append(plain_adapt)
        print(
            f"repeat {repeat}: IDW42={row['idw42_mae']:.2f} IDW111={row['idw111_mae']:.2f} "
            f"residual={row['residual_adapt_mae']:.2f} "
            f"plain_adapt={plain_adapt if plain_adapt is None else round(plain_adapt, 2)} "
            f"steps={steps}"
        )

    summary = {"folds": results["folds"], "config": vars(args)}
    for key in ("idw42_bin_accuracy", "idw111_bin_accuracy", "residual_bin_accuracy"):
        values = [fold[key] for fold in results["folds"] if key in fold]
        if values:
            summary[key] = round(sum(values) / len(values), 4)
    for key in ("idw42", "idw111", "residual_adapt", "plain_adapt"):
        values = results[key]
        if not values:
            continue
        mean = sum(values) / len(values)
        std = (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5
        summary[key] = {"mae_db": round(mean, 4), "mae_db_std": round(std, 4)}
    if results["plain_adapt"]:
        summary["paired"] = {
            "residual_minus_idw111": round(
                sum(a - b for a, b in zip(results["residual_adapt"], results["idw111"]))
                / len(results["residual_adapt"]),
                4,
            ),
            "residual_minus_plain_adapt": round(
                sum(a - b for a, b in zip(results["residual_adapt"], results["plain_adapt"]))
                / len(results["residual_adapt"]),
                4,
            ),
        }
    print("\nsummary:")
    for key in ("idw42", "idw111", "plain_adapt", "residual_adapt"):
        if key in summary:
            print(f"  {key:14s} {summary[key]['mae_db']:.2f} ± {summary[key]['mae_db_std']:.2f} dB")
    if "paired" in summary:
        print(f"  paired: {json.dumps(summary['paired'])}")

    out_path = Path(args.out) if args.out else Path(PROJECT_ROOT) / "training" / "runs_residual.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written -> {out_path}")

    config = {
        "arch": "unet",
        "version": "unet8_idw_residual_v1",
        "in_channels": 8,
        "base": base_config.get("base", 16),
        "grid": base_config.get("grid", 64),
        "channels": list(CHANNELS) + ["idw_prefill"],
        "rssi_min": RSSI_MIN,
        "rssi_max": RSSI_MAX,
        "normalization": "(rssi - rssi_min) / (rssi_max - rssi_min)",
        "output": "idw_prefill + residual (no sigmoid)",
        "head_init": "zero",
    }
    (Path(PROJECT_ROOT) / "training" / "model_config_residual.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    torch.save(
        {"model": model.state_dict(), "config": build_residual_config(base_config, in_channels, args.base_mode)},
        out_dir / "residual_adapted.pth",
    )
    if per_point_rows:
        import csv

        with (out_dir / "E3_per_point.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(per_point_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_point_rows)
    print(f"per-point rows: {len(per_point_rows)} -> {out_dir / 'E3_per_point.csv'}")


if __name__ == "__main__":
    main()
