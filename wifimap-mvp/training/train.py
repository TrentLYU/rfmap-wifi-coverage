# -*- coding: utf-8 -*-
"""Train the WiFiMap U-Net v1.

Usage (from the repository root, with the Python that has PyTorch installed):

    python -m training.train --smoke
    python -m training.train --scenes 240 --epochs 30

The script:
1. generates synthetic scenes in the canonical canvas frame;
2. trains a small U-Net with a masked L1 loss;
3. evaluates zero-shot on the real batches (batch2/3/room2);
4. fine-tunes on room1_batch1 with held-out label cells per fold;
5. writes checkpoints, model_config.json, metrics and a split manifest.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from .realdata import ROOM_SPECS, build_scene, resolve_data_dir
from .synthetic import (
    CHANNELS,
    GRID,
    IN_CHANNELS,
    RSSI_MAX,
    RSSI_MIN,
    make_scenes,
)
from .unet import UNet, masked_l1

RSSI_SPAN = RSSI_MAX - RSSI_MIN
PROJECT_ROOT = Path(__file__).resolve().parents[1]



def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_metrics(prediction, target, mask):
    weights = mask.clamp(0.0, 1.0)
    denominator = weights.sum().clamp(min=1.0)
    mae_norm = (torch.abs(prediction - target) * weights).sum() / denominator
    rmse_norm = torch.sqrt(((prediction - target) ** 2 * weights).sum() / denominator)
    return float(mae_norm * RSSI_SPAN), float(rmse_norm * RSSI_SPAN)


def stack_scenes(scenes):
    inputs = torch.stack([scene.inputs for scene in scenes])
    targets = torch.stack([scene.target for scene in scenes])
    masks = torch.stack([scene.target_mask for scene in scenes])
    return TensorDataset(inputs, targets, masks)


def evaluate_loader(model, loader):
    model.eval()
    total_num = 0.0
    total_den = 0.0
    with torch.no_grad():
        for inputs, targets, masks in loader:
            prediction = model(inputs)
            weights = masks.clamp(0.0, 1.0)
            total_num += float((torch.abs(prediction - targets) * weights).sum())
            total_den += float(weights.sum())
    return total_num / max(total_den, 1.0) * RSSI_SPAN


def evaluate_scene(model, scene):
    model.eval()
    with torch.no_grad():
        prediction = model(scene.inputs.unsqueeze(0))
    return masked_metrics(prediction, scene.target.unsqueeze(0), scene.target_mask.unsqueeze(0))


def split_label_mask(mask, seed: int, val_fraction: float = 0.3):
    flat = mask.view(-1)
    indices = torch.nonzero(flat > 0.5, as_tuple=False).view(-1)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(indices), generator=generator)
    n_val = max(1, int(round(len(indices) * val_fraction)))
    val_indices = indices[order[:n_val]]
    train_indices = indices[order[n_val:]]
    train_mask = torch.zeros_like(flat)
    val_mask = torch.zeros_like(flat)
    train_mask[train_indices] = 1.0
    val_mask[val_indices] = 1.0
    return train_mask.view_as(mask), val_mask.view_as(mask)


def finetune_scene(model, scene, steps: int, lr: float, seed: int):
    import torch.nn.functional  # noqa: F401

    train_mask, val_mask = split_label_mask(scene.target_mask, seed)
    student = copy.deepcopy(model)
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    inputs = scene.inputs.unsqueeze(0)
    target = scene.target.unsqueeze(0)
    for _ in range(steps):
        student.train()
        optimizer.zero_grad()
        prediction = student(inputs)
        loss = masked_l1(prediction, target, train_mask.unsqueeze(0))
        loss.backward()
        optimizer.step()
    student.eval()
    with torch.no_grad():
        prediction = student(inputs)
    mae, rmse = masked_metrics(prediction, target, val_mask.unsqueeze(0))
    return student, mae, rmse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=240)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grid", type=int, default=GRID)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=str, default=str(PROJECT_ROOT / "training" / "runs" / "v1"))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--smoke", action="store_true", help="tiny run to verify the pipeline")
    parser.add_argument("--no-real", action="store_true", help="skip real-data evaluation/fine-tuning")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--finetune-steps", type=int, default=150)
    parser.add_argument("--eval-seeds", type=int, default=3)
    parser.add_argument("--points-min", type=int, default=8)
    parser.add_argument("--points-max", type=int, default=100)
    parser.add_argument("--mix-dense", action="store_true", help="half scenes sparse, half dense")
    parser.add_argument("--feature-fusion", action="store_true", help="9 channels: + IDW + physical base")
    parser.add_argument("--l-shape", action="store_true", help="cut one corner to make L-shaped rooms")
    args = parser.parse_args()

    if args.smoke:
        args.scenes = 48
        args.epochs = 2
        args.folds = 2
        args.finetune_steps = 30
        args.eval_seeds = 2
        args.out = str(PROJECT_ROOT / "training" / "runs" / "smoke")

    torch.set_num_threads(max(1, args.threads))
    set_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = resolve_data_dir(args.data_dir)

    print(f"[1/5] generating {args.scenes} synthetic scenes (grid={args.grid}) ...")
    seeds = [args.seed + i for i in range(args.scenes)]
    n_train = int(args.scenes * 0.7)
    n_val = int(args.scenes * 0.15)
    train_seeds = seeds[:n_train]
    val_seeds = seeds[n_train:n_train + n_val]
    test_seeds = seeds[n_train + n_val:]

    started = time.time()
    def build_scenes(seeds):
        kwargs = dict(
            grid=args.grid,
            feature_fusion=args.feature_fusion,
            l_shape=args.l_shape,
        )
        if not args.mix_dense:
            return make_scenes(seeds, points_range=(args.points_min, args.points_max), **kwargs)
        half = len(seeds) // 2
        return make_scenes(seeds[:half], points_range=(args.points_min, args.points_max), **kwargs) + make_scenes(
            seeds[half:], points_range=(8, 100), **kwargs
        )

    train_scenes = build_scenes(train_seeds)
    val_scenes = build_scenes(val_seeds)
    test_scenes = build_scenes(test_seeds)
    print(f"      {len(train_scenes)} train / {len(val_scenes)} val / {len(test_scenes)} test "
          f"in {time.time() - started:.1f}s")

    train_loader = DataLoader(stack_scenes(train_scenes), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(stack_scenes(val_scenes), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(stack_scenes(test_scenes), batch_size=args.batch_size, shuffle=False)

    in_channels = 9 if args.feature_fusion else IN_CHANNELS
    model = UNet(
        in_channels=in_channels,
        base=16,
        residual=args.feature_fusion,
        base_channel=in_channels - 1 if args.feature_fusion else None,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    best_val = float("inf")
    history = []
    print(f"[2/5] training {args.epochs} epochs ...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        batches = 0
        for inputs, targets, masks in train_loader:
            optimizer.zero_grad()
            prediction = model(inputs)
            loss = masked_l1(prediction, targets, masks)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
        scheduler.step()
        val_mae = evaluate_loader(model, val_loader)
        record = {"epoch": epoch, "train_loss": total_loss / max(batches, 1), "val_mae_db": val_mae}
        history.append(record)
        print(f"      epoch {epoch:02d}  train_loss={record['train_loss']:.4f}  val_MAE={val_mae:.2f} dB")
        if val_mae < best_val:
            best_val = val_mae
            torch.save(
                {"model": model.state_dict(), "config": model_config(args.grid, in_channels, args.feature_fusion, args.l_shape)},
                out_dir / "best_model.pth",
            )

    if not (out_dir / "best_model.pth").exists():
        torch.save({"model": model.state_dict(), "config": model_config(args.grid, in_channels, args.feature_fusion, args.l_shape)}, out_dir / "best_model.pth")
    checkpoint = torch.load(out_dir / "best_model.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])

    print("[3/5] evaluating on synthetic test split ...")
    test_mae = evaluate_loader(model, test_loader)
    print(f"      synthetic test MAE = {test_mae:.2f} dB")

    metrics = {
        "synthetic_test_mae_db": test_mae,
        "best_val_mae_db": best_val,
        "history": history,
        "real_zero_shot": {},
        "real_finetune": {},
    }

    if not args.no_real:
        print("[4/5] zero-shot evaluation on real batches ...")
        for batch_id in ("room1_batch1", "room1_batch2", "room1_batch3", "room2_batch1"):
            if batch_id not in ROOM_SPECS:
                continue
            try:
                maes = []
                rmses = []
                for seed in range(args.eval_seeds):
                    scene = build_scene(
                        batch_id, data_dir, grid=args.grid, input_fraction=0.3, seed=seed
                    )
                    mae, rmse = evaluate_scene(model, scene)
                    maes.append(mae)
                    rmses.append(rmse)
                mean_mae = sum(maes) / len(maes)
                std_mae = (sum((x - mean_mae) ** 2 for x in maes) / len(maes)) ** 0.5
                metrics["real_zero_shot"][batch_id] = {
                    "mae_db": round(mean_mae, 3),
                    "mae_db_std": round(std_mae, 3),
                    "rmse_db": round(sum(rmses) / len(rmses), 3),
                    "runs": len(maes),
                }
                print(f"      {batch_id}: MAE={mean_mae:.2f}±{std_mae:.2f} dB "
                      f"(input 30%, labels 70%)")
            except Exception as exc:  # noqa: BLE001
                print(f"      {batch_id}: skipped ({exc})")

        print("[5/5] fine-tuning on room1_batch1 (held-out label cells per fold) ...")
        fold_maes = []
        best_student = None
        best_fold_mae = float("inf")
        for fold in range(args.folds):
            scene = build_scene(
                "room1_batch1", data_dir, grid=args.grid, input_fraction=0.3, seed=100 + fold
            )
            student, mae, rmse = finetune_scene(
                model, scene, steps=args.finetune_steps, lr=1e-4, seed=200 + fold
            )
            fold_maes.append(mae)
            print(f"      fold {fold + 1}: held-out MAE={mae:.2f} dB  RMSE={rmse:.2f} dB "
                  f"({scene.meta['input_points']} input / {scene.meta['label_points']} labels)")
            if mae < best_fold_mae:
                best_fold_mae = mae
                best_student = student
        if best_student is not None:
            torch.save(
                {"model": best_student.state_dict(), "config": model_config(args.grid, in_channels, args.feature_fusion, args.l_shape)},
                out_dir / "best_model_finetuned.pth",
            )
        mean = sum(fold_maes) / max(len(fold_maes), 1)
        std = (sum((x - mean) ** 2 for x in fold_maes) / max(len(fold_maes), 1)) ** 0.5
        metrics["real_finetune"]["room1_batch1"] = {
            "mae_db": round(mean, 3),
            "mae_db_std": round(std, 3),
            "folds": [round(x, 3) for x in fold_maes],
        }
        print(f"      room1_batch1 fine-tune held-out MAE = {mean:.2f}±{std:.2f} dB")

    manifest = {
        "base_seed": args.seed,
        "grid": args.grid,
        "train_seeds": train_seeds,
        "val_seeds": val_seeds,
        "test_seeds": test_seeds,
        "counts": {"train": len(train_seeds), "val": len(val_seeds), "test": len(test_seeds)},
    }
    (out_dir / "data_split_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "model_config.json").write_text(
        json.dumps(model_config(args.grid, in_channels, args.feature_fusion, args.l_shape), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nDone in {time.time() - started:.1f}s -> {out_dir}")
    print(f"  best synthetic: {out_dir / 'best_model.pth'}")
    if (out_dir / "best_model_finetuned.pth").exists():
        print(f"  fine-tuned:     {out_dir / 'best_model_finetuned.pth'}")


def model_config(
    grid: int,
    in_channels: int = IN_CHANNELS,
    feature_fusion: bool = False,
    l_shape: bool = False,
):
    channels = list(CHANNELS)
    if feature_fusion:
        channels.extend(["idw_prefill", "physical_base"])
    return {
        "arch": "unet",
        "in_channels": in_channels,
        "base": 16,
        "grid": grid,
        "channels": channels,
        "residual": bool(feature_fusion),
        "base_channel": in_channels - 1 if feature_fusion else None,
        "feature_fusion": bool(feature_fusion),
        "l_shape": bool(l_shape),
        "rssi_min": RSSI_MIN,
        "rssi_max": RSSI_MAX,
        "normalization": "(rssi - rssi_min) / (rssi_max - rssi_min)",
        "grid_convention": "row 0 = y=0 (bottom); x grows right; room bbox normalized to grid",
        "output_activation": "base + residual (no sigmoid)" if feature_fusion else "sigmoid",
        "trained_with": "synthetic scenes" + (" + L-shape" if l_shape else ""),
    }


if __name__ == "__main__":
    main()
