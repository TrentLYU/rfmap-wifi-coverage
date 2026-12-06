"""最新版最小回归、数据隔离与 Python/JavaScript 数值一致性检查。"""
from __future__ import annotations

import json
import re
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np

from .next_model import (FURNITURE, GRADE_THRESHOLDS, beta_predict, distilled_predict,
                         grade_index, normalize_scene, predict_grid, standard_predict)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rfmap-next"


def _fixture():
    return {"schema": "wifimap-next-v1",
            "room": {"width_m": 8, "depth_m": 7,
                     "outline": [[0, 0], [8, 0], [8, 4.5], [5, 4.5], [5, 7], [0, 7]]},
            "ap": {"x": 1.2, "y": 5.8},
            "walls": [{"kind": "wall", "x": 4, "y": 2.2, "w": .14, "h": 3.5,
                       "angle_deg": 0, "shape": "rect", "loss_db": 9}],
            "furniture": [{"kind": "sofa", "x": 2.8, "y": 2.5, "w": 2, "h": .9,
                           "angle_deg": 15, "shape": "rect", "loss_db": 2.5},
                          {"kind": "cabinet", "x": 6, "y": 1.2, "w": 1.2, "h": .6,
                           "angle_deg": 0, "shape": "rect", "loss_db": 4}],
            "points": [{"x": 1, "y": 1, "rssi_dbm": -49}, {"x": 3, "y": 1, "rssi_dbm": -45},
                       {"x": 6.5, "y": 1, "rssi_dbm": -58}, {"x": 1, "y": 5, "rssi_dbm": -36},
                       {"x": 4, "y": 4, "rssi_dbm": -52}, {"x": 4, "y": 6, "rssi_dbm": -63}]}


def _node_parity(project, xy, standard_model, distilled_model):
    script = r"""
global.window=globalThis;
const M=require('./wifimap-next/model.js');
let text='';process.stdin.on('data',d=>text+=d);process.stdin.on('end',()=>{
 const p=JSON.parse(text),scene=M.normalizeScene(p.project,'beta');
 const out=p.xy.map(([x,y])=>{const standard=M.standardPredict(scene,x,y,p.standard_model);
  const beta=M.betaPredict(scene,x,y);const distilled=M.distilledPredict(scene,x,y,p.distilled_model);
  return [standard,beta,distilled];});
 console.log(JSON.stringify(out));
});
"""
    payload = {"project": project, "xy": xy, "standard_model": standard_model, "distilled_model": distilled_model}
    result = subprocess.run(["node", "-e", script], cwd=ROOT, input=json.dumps(payload),
                            text=True, capture_output=True, check=True, timeout=30)
    return np.asarray(json.loads(result.stdout))


def main():
    checks = []
    def check(name, condition, detail=None):
        checks.append({"name": name, "passed": bool(condition), "detail": detail})
        if not condition:
            raise AssertionError(f"{name}: {detail}")

    check("five_grade_thresholds", list(GRADE_THRESHOLDS) == [-80, -70, -60, -50])
    check("grade_boundaries", np.array_equal(grade_index(np.array([-90, -80, -70, -60, -50, -30])),
                                             np.array([0, 1, 2, 3, 4, 4])))
    project = _fixture()
    standard = normalize_scene(project, "standard")
    with_points = deepcopy(project)
    with_points["points"] = [{"x": 2, "y": 2, "rssi_dbm": -10}]
    changed = normalize_scene(with_points, "standard")
    check("standard_does_not_calibrate_from_rssi",
          abs(float(standard_predict(standard, 2, 2)) - float(standard_predict(changed, 2, 2))) < 1e-12)
    moved = deepcopy(project); moved["ap"] = {"x": 6.5, "y": 1.5}
    check("ap_position_changes_prediction",
          abs(float(standard_predict(standard, 2, 2)) -
              float(standard_predict(normalize_scene(moved, "standard"), 2, 2))) > .1)
    check("all_common_furniture_supported", all(key in FURNITURE for key in
          ("cabinet", "bed", "sofa", "chair", "toilet", "table", "fridge", "wardrobe")))
    grid = predict_grid(project, "standard", grid_n=32)
    check("complex_outline_masks_cutout", int(np.sum(grid["inside_room"])) < 32 * 32)
    beta_scene = normalize_scene(project, "beta")
    xy = np.array([[p["x"], p["y"]] for p in beta_scene["points"]])
    anchor_pred = beta_predict(beta_scene, xy[:, 0], xy[:, 1])
    check("beta_reproduces_visible_anchors",
          float(np.max(np.abs(anchor_pred - np.array([p["rssi_dbm"] for p in beta_scene["points"]])))) < 1e-8)
    try:
        bad = deepcopy(project); bad["points"] = bad["points"][:2]
        predict_grid(bad, "beta", grid_n=16)
        check("beta_requires_three_anchors", False)
    except ValueError:
        check("beta_requires_three_anchors", True)

    split = json.loads((OUT / "split.json").read_text(encoding="utf-8"))
    total_train = total_test = 0
    for batch, value in split["batches"].items():
        train, test = set(value["train_ids"]), set(value["test_ids"])
        check(f"split_disjoint_{batch}", not train & test)
        check(f"split_complete_{batch}", len(train | test) == value["total"])
        total_train += len(train); total_test += len(test)
    check("split_70_30_counts", (total_train, total_test) == (172, 75), [total_train, total_test])
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    check("external_metrics_use_75_points", metrics["overall"]["beta"]["n"] == 75)
    check("five_grade_support_is_explicit", metrics["overall"]["beta"]["support"] == [0, 0, 0, 0, 75])
    check("distillation_uses_no_real_labels", metrics["distillation"]["real_labels_used"] is False)
    app = (OUT / "app.html").read_text(encoding="utf-8")
    check("offline_app_has_no_external_script_or_placeholder",
          "<script src=" not in app and "RFMAP_EVALUATION=null" not in app and "RFMAP_STANDARD_MODEL=null" not in app)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    missing = []
    for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", readme):
        if target.startswith(("http://", "https://", "#")):
            continue
        local = target.split("#", 1)[0]
        if local and not (ROOT / local).exists():
            missing.append(local)
    check("readme_local_links_exist", not missing, missing)

    standard_model = json.loads((OUT / "standard_model.json").read_text(encoding="utf-8"))
    distilled_model = json.loads((OUT / "distilled_model.json").read_text(encoding="utf-8"))
    query = [[.5, .5], [2, 2], [3.9, 2.2], [6.8, 1.4], [4, 5.8], [1.2, 5.8]]
    py_standard = standard_predict(standard, [p[0] for p in query], [p[1] for p in query], standard_model)
    py_beta = beta_predict(beta_scene, [p[0] for p in query], [p[1] for p in query])
    py_distilled = distilled_predict(beta_scene, [p[0] for p in query], [p[1] for p in query], distilled_model)
    python_values = np.column_stack([py_standard, py_beta, py_distilled])
    js_values = _node_parity(project, query, standard_model, distilled_model)
    difference = float(np.max(np.abs(python_values - js_values)))
    check("python_javascript_numerical_parity", difference < 1e-8, {"max_abs_db": difference})

    payload = {"schema": "wifimap-next-checks-v1", "passed": all(c["passed"] for c in checks),
               "count": len(checks), "checks": checks}
    (OUT / "checks.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


if __name__ == "__main__":
    main()
