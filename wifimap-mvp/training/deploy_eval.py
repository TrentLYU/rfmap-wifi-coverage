# -*- coding: utf-8 -*-
"""Generic deployment-budget evaluation.

The room is a parameter (no hard-coded room2), the split can come from a frozen
manifest, and the loaded checkpoint is recorded by path, SHA-256 and source fold.

    python -m training.deploy_eval --room room2_batch1 \
        --adapted-checkpoint training/runs_opt_v2/c_path/residual_adapted.pth \
        --base-mode path_residual --source-fold 4
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from .binning import bin_index, bin_metrics
from .budget_eval import KS, SEEDS, path_loss_predict, path_residual_predict, split_k
from .eval_utils import idw_predict_points, metrics
from .fair_compare import unet_errors
from .realdata import PROJECT_ROOT, ROOM_SPECS, build_scene, cell_of, load_points, resolve_data_dir, to_canvas, transform_ap
from .unet import UNet


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_residual(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    in_channels = int(config.get("in_channels", 8))
    model = UNet(
        in_channels=in_channels,
        base=config.get("base", 16),
        residual=True,
        base_channel=config.get("base_channel", in_channels - 1),
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def load_manifest(path: Path | None, room: str):
    if path is None:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if room in payload:
        payload = payload[room]
    return payload


def split_from_manifest(manifest, k: int, seed: int):
    block = manifest[str(k)][str(seed)]
    return sorted(int(value) for value in block["input_ids"]), sorted(int(value) for value in block["label_ids"])


def input_isolation_ok(room: str, data_dir: Path, split, base_mode: str) -> bool:
    scene = build_scene(room, data_dir, split=split, add_idw=True, base_mode=base_mode)
    if not scene.labels:
        return True
    overrides = {scene.labels[0]["id"]: scene.labels[0]["rssi"] + 5.0}
    changed = build_scene(
        room,
        data_dir,
        split=split,
        add_idw=True,
        base_mode=base_mode,
        rssi_overrides=overrides,
    )
    return bool(torch.equal(scene.inputs, changed.inputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room", default="room2_batch1", choices=tuple(ROOM_SPECS))
    parser.add_argument("--split-manifest", default=None)
    parser.add_argument("--zero-checkpoint", default=str(PROJECT_ROOT / "training" / "runs_opt_v2" / "residual_zero.pth"))
    parser.add_argument("--adapted-checkpoint", default=str(PROJECT_ROOT / "training" / "runs_opt_v2" / "residual_adapted.pth"))
    parser.add_argument("--source-fold", type=int, default=None)
    parser.add_argument("--source-note", default="")
    parser.add_argument("--base-mode", default="idw", choices=("idw", "path_residual", "idw_physical"))
    parser.add_argument("--blend-alpha", type=float, default=0.5)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "training" / "runs_opt_v2"))
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    room = args.room
    spec = ROOM_SPECS[room]
    width = float(spec["width_m"])
    depth = float(spec["depth_m"])
    points = to_canvas(load_points(data_dir / spec["file"]), width, spec["x_from_right"])
    ap = transform_ap(spec["ap"], width, spec["x_from_right"])
    zero = load_residual(Path(args.zero_checkpoint))
    adapted = load_residual(Path(args.adapted_checkpoint))
    manifest = load_manifest(args.split_manifest, room)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "room": room,
        "room_meta": {
            "width_m": width,
            "depth_m": depth,
            "x_from_right": bool(spec["x_from_right"]),
            "ap_original": list(spec["ap"]),
            "ap_canvas": list(ap),
            "points": len(points),
        },
        "protocol": "K visible points, remaining points scored at grid-cell centres; no target labels used for adaptation",
        "split_manifest": str(args.split_manifest) if args.split_manifest else "generated_split_k",
        "source": {
            "zero_checkpoint": str(args.zero_checkpoint),
            "zero_sha256": sha256_file(Path(args.zero_checkpoint)),
            "adapted_checkpoint": str(args.adapted_checkpoint),
            "adapted_sha256": sha256_file(Path(args.adapted_checkpoint)),
            "source_fold": args.source_fold,
            "source_note": args.source_note,
            "base_mode": args.base_mode,
        },
        "blend_alpha": args.blend_alpha,
        "k": {},
    }
    rows_csv = []
    methods = ("idw", "path_loss", "path_residual", "blend", "residual", "zero")
    for k in KS:
        if k >= len(points):
            continue
        per_method = {name: [] for name in methods}
        for seed in SEEDS:
            if manifest is not None:
                input_ids, label_ids = split_from_manifest(manifest, k, seed)
            else:
                input_ids, label_ids = split_k(len(points), k, seed)
            split = {"input_ids": input_ids, "label_ids": label_ids}
            scene = build_scene(room, data_dir, split=split, add_idw=True, base_mode=args.base_mode)
            label_points = scene.labels
            queries = []
            for point in label_points:
                row, col = cell_of(point, width, depth, 64)
                queries.append({"x": (col + 0.5) / 64 * width, "y": (row + 0.5) / 64 * depth})
            truths = [point["rssi"] for point in label_points]

            idw = idw_predict_points(scene.input_points, queries)
            path = path_loss_predict(scene.input_points, queries, ap)
            path_resid = path_residual_predict(scene.input_points, queries, ap)
            blend = [args.blend_alpha * a + (1.0 - args.blend_alpha) * b for a, b in zip(idw, path_resid)]
            residual_errors, residual_rows = unet_errors(adapted, scene, label_points)
            zero_errors, zero_rows = unet_errors(zero, scene, label_points)
            predictions = {
                "idw": idw,
                "path_loss": path,
                "path_residual": path_resid,
                "blend": blend,
                "residual": [row["pred"] for row in residual_rows],
                "zero": [row["pred"] for row in zero_rows],
            }
            for method, values in predictions.items():
                errors = [pred - truth for pred, truth in zip(values, truths)]
                levels = bin_metrics(truths, values)
                per_method[method].append(
                    {
                        "mae_db": metrics(errors)["mae_db"],
                        "rmse_db": metrics(errors)["rmse_db"],
                        "bin_accuracy": levels["accuracy"],
                        "ordinal_mae": levels["ordinal_mae"],
                    }
                )
                if method in ("idw", "path_residual", "blend", "residual"):
                    for point, truth, prediction in zip(label_points, truths, values):
                        rows_csv.append(
                            {
                                "room": room,
                                "K": k,
                                "seed": seed,
                                "method": method,
                                "point_id": point["id"],
                                "truth_dbm": round(truth, 4),
                                "pred_dbm": round(prediction, 4),
                                "error_db": round(prediction - truth, 4),
                                "true_bin": bin_index(truth),
                                "pred_bin": bin_index(prediction),
                            }
                        )
        headline = {
            method: {
                key: round(sum(item[key] for item in items) / len(items), 4)
                for key in ("mae_db", "rmse_db", "bin_accuracy", "ordinal_mae")
            }
            for method, items in per_method.items()
        }
        headline["zero_equals_base_max_abs_diff"] = round(
            max(
                abs(a - b)
                for a, b in zip(
                    [row["pred"] for row in zero_rows],
                    path_resid if args.base_mode in ("path_residual", "idw_physical") else idw,
                )
            ),
            8,
        )
        report["k"][str(k)] = headline
        print(
            f"{room} K={k}: IDW={headline['idw']['mae_db']:.2f} "
            f"blend={headline['blend']['mae_db']:.2f} "
            f"path+resid={headline['path_residual']['mae_db']:.2f} "
            f"residual={headline['residual']['mae_db']:.2f} "
            f"zero={headline['zero']['mae_db']:.2f}"
        )

    first_split = None
    if report["k"]:
        first_k = int(next(iter(report["k"])))
        if manifest is not None:
            input_ids, label_ids = split_from_manifest(manifest, first_k, 0)
        else:
            input_ids, label_ids = split_k(len(points), first_k, 0)
        first_split = {"input_ids": input_ids, "label_ids": label_ids}
        report["input_isolation_ok"] = input_isolation_ok(room, data_dir, first_split, args.base_mode)

    stem = f"deploy_{room}"
    (out_dir / f"{stem}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / f"{stem}_per_point.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_csv[0].keys()))
        writer.writeheader()
        writer.writerows(rows_csv)
    print(f"written -> {out_dir / (stem + '.json')}  ({len(rows_csv)} per-point rows)")


if __name__ == "__main__":
    main()
