"""RF Map 最新版的标准 / Beta 共享推理核心。

标准版只读取户型、AP、墙体和家具；Beta 额外读取用户显式给出的少量
RSSI 锚点。两个版本都输出连续 dBm，随后才映射到固定五档。这里的物理
模型是可审计的工程近似，不是电磁全波仿真；家具默认衰减不是材质实测值。
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

GRADE_THRESHOLDS = (-80.0, -70.0, -60.0, -50.0)
GRADE_NAMES = ("很差", "较差", "一般", "好", "非常好")
GRADE_COLORS = ("#c65f55", "#d99a55", "#ded58a", "#83b99a", "#27795f")
FURNITURE = {
    "cabinet": {"label": "柜子", "w": 1.2, "h": 0.6, "loss_db": 4.0},
    "wardrobe": {"label": "衣柜", "w": 1.6, "h": 0.6, "loss_db": 4.0},
    "bed": {"label": "床", "w": 2.0, "h": 1.8, "loss_db": 2.0},
    "sofa": {"label": "沙发", "w": 2.0, "h": 0.9, "loss_db": 2.5},
    "chair": {"label": "椅子", "w": 0.5, "h": 0.5, "loss_db": 0.6},
    "table": {"label": "桌子", "w": 1.4, "h": 0.7, "loss_db": 1.5},
    "toilet": {"label": "马桶", "w": 0.7, "h": 0.6, "loss_db": 3.0},
    "bookshelf": {"label": "书架", "w": 1.2, "h": 0.35, "loss_db": 3.0},
    "fridge": {"label": "冰箱", "w": 0.7, "h": 0.7, "loss_db": 6.0},
    "washer": {"label": "洗衣机", "w": 0.6, "h": 0.6, "loss_db": 2.0},
    "bathtub": {"label": "浴缸", "w": 1.7, "h": 0.8, "loss_db": 2.0},
    "tv": {"label": "电视柜", "w": 1.6, "h": 0.4, "loss_db": 2.0},
    "plant": {"label": "绿植", "w": 0.5, "h": 0.5, "loss_db": 1.0},
}
THIRD_VERSION_PRIOR = {"rssi_1m_dbm": -33.72397218598958, "path_loss_exponent": 0.7145038792871445}


def _finite(value, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} 必须是有限数值")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} 必须是有限数值")
    return result


def normalize_scene(project: dict, mode: str = "standard", allow_outside_points: bool = False) -> dict:
    if mode not in ("standard", "beta"):
        raise ValueError("mode 必须是 standard 或 beta")
    room = project.get("room") or {}
    width = _finite(room.get("width_m", room.get("w")), "room.width_m")
    depth = _finite(room.get("depth_m", room.get("h")), "room.depth_m")
    if not (0.5 <= width <= 100 and 0.5 <= depth <= 100):
        raise ValueError("户型宽深必须在 0.5–100 m 之间")
    outline = room.get("outline") or [[0, 0], [width, 0], [width, depth], [0, depth]]
    if len(outline) < 3:
        raise ValueError("户型轮廓至少需要 3 个顶点")
    outline = [[_finite(p[0], "outline.x"), _finite(p[1], "outline.y")] for p in outline]
    if abs(polygon_area(outline)) < 0.05:
        raise ValueError("户型轮廓面积过小")
    ap_raw = project.get("ap") or {}
    ap = {"x": _finite(ap_raw.get("x"), "ap.x"), "y": _finite(ap_raw.get("y"), "ap.y")}
    if not allow_outside_points and not (0 <= ap["x"] <= width and 0 <= ap["y"] <= depth):
        raise ValueError("AP 必须位于户型外接框内")
    scene = {"room": {"width_m": width, "depth_m": depth, "outline": outline},
             "ap": ap, "walls": [], "furniture": [], "points": [],
             "allow_outside_points": bool(allow_outside_points), "out_of_outline_points": []}
    for category in ("walls", "furniture"):
        for index, raw in enumerate(project.get(category) or []):
            item = {key: _finite(raw.get(key), f"{category}[{index}].{key}")
                    for key in ("x", "y", "w", "h")}
            if item["w"] <= 0 or item["h"] <= 0 or item["w"] > 20 or item["h"] > 20:
                raise ValueError(f"{category}[{index}] 宽深必须在 0–20 m 之间")
            item["angle_deg"] = _finite(raw.get("angle_deg", 0), "angle_deg") % 360
            item["shape"] = raw.get("shape", "rect")
            if item["shape"] not in ("rect", "ellipse", "circle"):
                raise ValueError("家具 shape 仅支持 rect / ellipse / circle")
            kind = str(raw.get("kind", "wall" if category == "walls" else "cabinet"))
            item["kind"] = kind
            item["name"] = str(raw.get("name") or ("墙体" if category == "walls" else FURNITURE.get(kind, FURNITURE["cabinet"])["label"]))
            default_loss = 8.0 if category == "walls" else FURNITURE.get(kind, FURNITURE["cabinet"])["loss_db"]
            item["loss_db"] = _finite(raw.get("loss_db", default_loss), "loss_db")
            if not (0 <= item["loss_db"] <= 40):
                raise ValueError("单个障碍物衰减必须在 0–40 dB 之间")
            scene[category].append(item)
    seen = set()
    for index, raw in enumerate(project.get("points") or []):
        point = {"x": _finite(raw.get("x"), f"points[{index}].x"),
                 "y": _finite(raw.get("y"), f"points[{index}].y"),
                 "rssi_dbm": _finite(raw.get("rssi_dbm", raw.get("rssi")), f"points[{index}].rssi_dbm")}
        if not (-120 <= point["rssi_dbm"] <= 0):
            raise ValueError("RSSI 必须在 -120–0 dBm 之间；若原表省略负号请先转换")
        key = (round(point["x"], 6), round(point["y"], 6))
        if key in seen:
            raise ValueError(f"实测点坐标重复：{key}")
        seen.add(key)
        if not inside_or_on(point["x"], point["y"], outline):
            if not allow_outside_points:
                raise ValueError(f"实测点 {key} 位于户型轮廓外")
            scene["out_of_outline_points"].append(key)
        scene["points"].append(point)
    if mode == "beta" and len(scene["points"]) < 3:
        raise ValueError("Beta 至少需要 3 个实测点，建议分散布置 5–8 个")
    return scene


def polygon_area(outline) -> float:
    return 0.5 * sum(outline[i][0] * outline[(i + 1) % len(outline)][1]
                     - outline[(i + 1) % len(outline)][0] * outline[i][1]
                     for i in range(len(outline)))


def point_in_polygon(x, y, outline):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    inside = np.zeros(np.broadcast_shapes(x.shape, y.shape), dtype=bool)
    x, y = np.broadcast_arrays(x, y)
    for i, (x1, y1) in enumerate(outline):
        x2, y2 = outline[(i + 1) % len(outline)]
        if y1 == y2:
            continue
        crosses = (y1 > y) != (y2 > y)
        intersection = (x2 - x1) * (y - y1) / (y2 - y1) + x1
        inside ^= crosses & (x < intersection)
    return inside


def inside_or_on(x: float, y: float, outline, eps=1e-8) -> bool:
    if bool(point_in_polygon(x, y, outline)):
        return True
    for i, (x1, y1) in enumerate(outline):
        x2, y2 = outline[(i + 1) % len(outline)]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) <= eps and min(x1, x2) - eps <= x <= max(x1, x2) + eps and min(y1, y2) - eps <= y <= max(y1, y2) + eps:
            return True
    return False


def _local(ap, x, y, obj):
    angle = math.radians(obj.get("angle_deg", 0))
    c, s = math.cos(angle), math.sin(angle)
    def rotate(px, py):
        dx, dy = px - obj["x"], py - obj["y"]
        return c * dx + s * dy, -s * dx + c * dy
    ax, ay = rotate(ap[0], ap[1])
    qx, qy = rotate(x, y)
    return ax, ay, qx, qy


def segment_object_hit(ap, x, y, obj):
    """AP 到查询点的线段是否穿过旋转矩形或椭圆。"""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ax, ay, qx, qy = _local(ap, x, y, obj)
    if obj.get("shape", "rect") in ("ellipse", "circle"):
        rx, ry = obj["w"] / 2, obj["h"] / 2
        ax, ay, qx, qy = ax / rx, ay / ry, qx / rx, qy / ry
        dx, dy = qx - ax, qy - ay
        a = dx * dx + dy * dy
        b = 2 * (ax * dx + ay * dy)
        c = ax * ax + ay * ay - 1
        disc = b * b - 4 * a * c
        safe_a = np.where(np.abs(a) < 1e-16, 1, a)
        root = np.sqrt(np.maximum(disc, 0))
        lo, hi = (-b - root) / (2 * safe_a), (-b + root) / (2 * safe_a)
        return (a >= 1e-16) & (disc > 1e-14) & (hi > np.maximum(lo, 1e-7)) & (lo < 1 - 1e-7)
    lo = np.zeros(np.broadcast_shapes(x.shape, y.shape), dtype=float)
    hi = np.ones_like(lo)
    for origin, delta, low, high in ((ax, qx - ax, -obj["w"] / 2, obj["w"] / 2),
                                     (ay, qy - ay, -obj["h"] / 2, obj["h"] / 2)):
        parallel = np.abs(delta) < 1e-12
        safe = np.where(parallel, 1, delta)
        t0, t1 = (low - origin) / safe, (high - origin) / safe
        lo = np.maximum(lo, np.where(parallel, -np.inf, np.minimum(t0, t1)))
        hi = np.minimum(hi, np.where(parallel, np.inf, np.maximum(t0, t1)))
        hi = np.where(parallel & ((origin < low) | (origin > high)), -1, hi)
    return (hi > np.maximum(lo, 1e-7)) & (lo < 1 - 1e-7)


def attenuation_at(scene, x, y):
    loss = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)), dtype=float)
    ap = (scene["ap"]["x"], scene["ap"]["y"])
    for obj in list(scene.get("walls", [])) + list(scene.get("furniture", [])):
        loss += segment_object_hit(ap, x, y, obj) * obj["loss_db"]
    return loss


def log_distance_at(scene, x, y):
    distance = np.maximum(np.hypot(np.asarray(x) - scene["ap"]["x"], np.asarray(y) - scene["ap"]["y"]), 1.0)
    return np.log10(distance)


def standard_predict(scene, x, y, model=None):
    model = model or THIRD_VERSION_PRIOR
    return (float(model["rssi_1m_dbm"]) - 10 * float(model["path_loss_exponent"]) * log_distance_at(scene, x, y)
            - attenuation_at(scene, x, y))


def fit_standard(training_scenes: Iterable[dict]):
    """仅用允许的训练点，以训练 MAE 选择 n，并用中位数拟合 1 m RSSI。"""
    scenes = [normalize_scene(scene, "standard", scene.get("allow_outside_points", False)) for scene in training_scenes]
    if not scenes or not any(scene["points"] for scene in scenes):
        raise ValueError("标准模型拟合需要至少一个训练点")
    candidates = []
    for exponent in np.linspace(0.5, 4.0, 351):
        offsets = []
        for scene in scenes:
            for point in scene["points"]:
                x, y, rssi = point["x"], point["y"], point["rssi_dbm"]
                base = float(log_distance_at(scene, x, y))
                loss = float(attenuation_at(scene, x, y))
                offsets.append(rssi + 10 * exponent * base + loss)
        intercept = float(np.median(offsets))
        errors = []
        for scene in scenes:
            for point in scene["points"]:
                pred = float(standard_predict(scene, point["x"], point["y"],
                                              {"rssi_1m_dbm": intercept, "path_loss_exponent": exponent}))
                errors.append(abs(pred - point["rssi_dbm"]))
        candidates.append((float(np.mean(errors)), float(exponent), intercept))
    mae, exponent, intercept = min(candidates, key=lambda row: (row[0], row[1]))
    return {"schema": "wifimap-standard-v1", "rssi_1m_dbm": intercept,
            "path_loss_exponent": exponent, "training_mae_db": mae,
            "training_points": sum(len(scene["points"]) for scene in scenes),
            "training_batches": len(scenes), "fit_rule": "n grid 0.5..4.0 step .01; median intercept; minimum training MAE",
            "furniture_losses": "engineering defaults; not fitted or validated per material"}


def _anchors(scene):
    return scene.get("points") or []


def _calibrated_parameters(scene, exponent, loo_mae=None):
    offsets = []
    for point in _anchors(scene):
        x, y = point["x"], point["y"]
        offsets.append(point["rssi_dbm"] + 10 * exponent * float(log_distance_at(scene, x, y))
                       + float(attenuation_at(scene, x, y)))
    return {"rssi_1m_dbm": float(np.median(offsets)), "path_loss_exponent": float(exponent),
            "anchor_count": len(offsets), "anchor_loo_mae_db": loo_mae,
            "calibration": "median anchor intercept; obstacle-aware IDW residual p=2"}


def _idw_values(scene, x, y, values, power=2.0, obstacle_aware=False):
    points = _anchors(scene)
    dx = np.asarray(x)[..., None] - np.array([p["x"] for p in points])
    dy = np.asarray(y)[..., None] - np.array([p["y"] for p in points])
    distance = np.hypot(dx, dy)
    weights = 1 / np.maximum(distance, 0.05) ** power
    if obstacle_aware and (scene.get("walls") or scene.get("furniture")):
        # 残差也不应毫无惩罚地穿墙传播；这是插值权重，不是第二次扣除 RSSI。
        for index, point in enumerate(points):
            loss = np.zeros_like(distance[..., index])
            origin = (point["x"], point["y"])
            for obj in list(scene.get("walls", [])) + list(scene.get("furniture", [])):
                loss += segment_object_hit(origin, x, y, obj) * obj["loss_db"]
            weights[..., index] *= np.exp(-0.08 * loss)
    result = (weights * np.asarray(values)).sum(axis=-1) / weights.sum(axis=-1)
    exact = distance < 1e-12
    has_exact = exact.any(axis=-1)
    indices = exact.argmax(axis=-1)
    return np.where(has_exact, np.asarray(values)[indices], result)


def idw_predict(scene, x, y, power=2.0):
    points = _anchors(scene)
    if not points:
        raise ValueError("IDW 至少需要一个实测点")
    return _idw_values(scene, x, y, [p["rssi_dbm"] for p in points], power)


def _beta_predict_fixed(scene, x, y, exponent, power=2.0):
    params = _calibrated_parameters(scene, exponent)
    base = standard_predict(scene, x, y, params)
    base_anchors = [float(standard_predict(scene, p["x"], p["y"], params)) for p in _anchors(scene)]
    residuals = [p["rssi_dbm"] - pred for p, pred in zip(_anchors(scene), base_anchors)]
    return base + _idw_values(scene, x, y, residuals, power, obstacle_aware=True)


def beta_parameters(scene, exponent=None):
    """只用当前可见锚点选择 n；隐藏测试点绝不进入留一法。"""
    points = _anchors(scene)
    if len(points) < 3:
        raise ValueError("Beta 至少需要 3 个实测点")
    if exponent is not None or len(points) < 5:
        return _calibrated_parameters(scene, 2.0 if exponent is None else float(exponent))
    candidates = []
    for candidate in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        errors = []
        for index, held_out in enumerate(points):
            visible = [p for i, p in enumerate(points) if i != index]
            local_scene = dict(scene)
            local_scene["points"] = visible
            pred = float(_beta_predict_fixed(local_scene, held_out["x"], held_out["y"], candidate))
            errors.append(abs(pred - held_out["rssi_dbm"]))
        # 轻微向自由空间/普通室内先验收缩，避免少量点选出极端指数。
        score = float(np.mean(errors)) + 0.04 * (candidate - 2.5) ** 2
        candidates.append((score, candidate, float(np.mean(errors))))
    score, exponent, loo_mae = min(candidates, key=lambda row: (row[0], abs(row[1] - 2.5), row[1]))
    params = _calibrated_parameters(scene, exponent, loo_mae)
    params["selection_score_db"] = score
    params["exponent_candidates"] = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    return params


def beta_predict(scene, x, y, power=2.0):
    return _beta_predict_fixed(scene, x, y, beta_parameters(scene)["path_loss_exponent"], power)


DISTILL_FEATURES = ("bias", "idw_minus_beta_over_20", "log_distance_over_2", "attenuation_over_30",
                    "nearest_anchor_over_10", "ap_distance_over_15", "beta_plus_50_over_30",
                    "residual_times_distance")


def distill_features(scene, x, y):
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    base, raw = beta_predict(scene, x, y), idw_predict(scene, x, y)
    residual = (raw - base) / 20
    nearest = np.minimum(nearest_anchor_distance(scene, x, y), 10) / 10
    distance = np.minimum(np.hypot(x - scene["ap"]["x"], y - scene["ap"]["y"]), 15) / 15
    return np.stack([np.ones_like(x), residual, log_distance_at(scene, x, y) / 2,
                     attenuation_at(scene, x, y) / 30, nearest, distance, (base + 50) / 30,
                     residual * np.minimum(nearest * 10 / 3, 1)], axis=-1)


def distilled_predict(scene, x, y, distilled_model):
    """合成物理教师的线性学生残差；不使用任何真实测试标签训练。"""
    if not distilled_model or distilled_model.get("schema") != "wifimap-distilled-residual-v1":
        raise ValueError("缺少有效的合成蒸馏学生模型")
    if tuple(distilled_model.get("features", ())) != DISTILL_FEATURES:
        raise ValueError("蒸馏学生特征版本不一致")
    base = beta_predict(scene, x, y)
    weights = np.asarray(distilled_model["weights"], dtype=float)
    correction = 20 * (distill_features(scene, x, y) @ weights)
    correction = np.clip(correction, -float(distilled_model.get("max_correction_db", 15)),
                         float(distilled_model.get("max_correction_db", 15)))
    return base + correction


def predict(scene, x, y, mode="standard", model=None):
    return standard_predict(scene, x, y, model) if mode == "standard" else beta_predict(scene, x, y)


def grade_index(values):
    """0..4；恰好位于阈值时进入较强的一档。"""
    return np.searchsorted(np.asarray(GRADE_THRESHOLDS), np.asarray(values, dtype=float), side="right")


def nearest_anchor_distance(scene, x, y):
    points = _anchors(scene)
    if not points:
        return np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), np.inf)
    distances = [np.hypot(np.asarray(x) - p["x"], np.asarray(y) - p["y"]) for p in points]
    return np.minimum.reduce(distances)


def predict_grid(project, mode="standard", model=None, grid_n=64, distilled_model=None):
    scene = normalize_scene(project, mode)
    if not (16 <= grid_n <= 160):
        raise ValueError("grid_n 必须在 16–160 之间")
    width, depth = scene["room"]["width_m"], scene["room"]["depth_m"]
    xs = (np.arange(grid_n) + 0.5) / grid_n * width
    ys = (np.arange(grid_n) + 0.5) / grid_n * depth
    x, y = np.meshgrid(xs, ys)
    mask = point_in_polygon(x, y, scene["room"]["outline"])
    values = predict(scene, x, y, mode, model)
    if mode == "beta" and distilled_model is not None:
        values = distilled_predict(scene, x, y, distilled_model)
    nearest = nearest_anchor_distance(scene, x, y)
    if mode == "beta":
        disagreement = np.abs(values - idw_predict(scene, x, y))
        uncertainty = 2 + np.minimum(nearest, 5) * 1.2 + np.minimum(disagreement, 10) * 0.3
    else:
        uncertainty = np.full_like(values, 8.0) + np.minimum(attenuation_at(scene, x, y), 30) * 0.2
    return {"x": xs, "y": ys, "rssi_dbm": np.where(mask, values, np.nan),
            "grade": np.where(mask, grade_index(values) + 1, 0), "inside_room": mask,
            "uncertainty_db": np.where(mask, uncertainty, np.nan),
            "nearest_anchor_m": np.where(mask, nearest, np.nan),
            "scene": scene}
