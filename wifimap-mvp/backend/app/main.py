from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import json
import sqlite3

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import rooms as room_geometry
from . import model_service
from .data_loader import load_rssi_file
from .interpolation import idw_grid

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BACKEND_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
MEASUREMENT_DIR = DATA_DIR / "measurements"
DB_PATH = DATA_DIR / "wifimap.sqlite3"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MEASUREMENT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="WiFiMap API", version="0.1.0",
              description="Research MVP for indoor RSSI data management and U-Net inference integration.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def init_db():
    with get_db() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            floorplan_path TEXT,
            room_id TEXT NOT NULL DEFAULT 'room1'
        )
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS measurements (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            file_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            ap_x REAL NOT NULL,
            ap_y REAL NOT NULL,
            frequency_ghz REAL NOT NULL,
            point_count INTEGER NOT NULL,
            rssi_min REAL NOT NULL,
            rssi_max REAL NOT NULL,
            source_format TEXT NOT NULL,
            points_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
        )
        """)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(projects)")}
        if "room_config_json" not in columns:
            conn.execute("ALTER TABLE projects ADD COLUMN room_config_json TEXT")
        if "room_id" not in columns:
            conn.execute("ALTER TABLE projects ADD COLUMN room_id TEXT NOT NULL DEFAULT 'room1'")
            # Existing projects named 户型2 (or *2*) are treated as room2 for the
            # fallback path when no room_config_json has been saved yet.
            conn.execute(
                "UPDATE projects SET room_id = 'room2' WHERE (name LIKE '%户型2%' OR name LIKE '%户型 2%') AND room_id = 'room1'"
            )

@app.on_event("startup")
def startup():
    init_db()

def project_exists(project_id: str):
    with get_db() as conn:
        row = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
    return row is not None

def get_project_row(project_id: str):
    with get_db() as conn:
        return conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()

def get_measurement_row(project_id: str, measurement_id: str):
    with get_db() as conn:
        return conn.execute(
            "SELECT * FROM measurements WHERE id = ? AND project_id = ?",
            (measurement_id, project_id),
        ).fetchone()

def project_floorplan(project_id: str):
    """Return (public_url, absolute_path) for the project floor plan."""
    row = get_project_row(project_id)
    if row is None or not row["floorplan_path"]:
        return None, None
    relative = row["floorplan_path"]
    file_path = UPLOAD_DIR / Path(relative).name
    if not file_path.exists():
        return relative, None
    return relative, file_path

def parse_points(points_json: str):
    try:
        points = json.loads(points_json)
    except (TypeError, ValueError):
        return []
    return [p for p in points if p.get("rssi_dbm") is not None]

def remove_stored_file(directory: Path, file_name_or_path: str | None):
    """Delete a file only if it really lives directly inside ``directory``."""
    if not file_name_or_path:
        return
    name = Path(str(file_name_or_path)).name
    if not name:
        return
    try:
        directory_resolved = directory.resolve()
        candidate = (directory / name).resolve()
        candidate.relative_to(directory_resolved)
    except (OSError, ValueError):
        return
    try:
        if candidate.is_file():
            candidate.unlink()
    except OSError:
        pass

def get_project_room_config(project_id: str):
    row = get_project_row(project_id)
    if row is None:
        return None
    try:
        text = row["room_config_json"]
    except (IndexError, KeyError):
        return None
    if not text:
        return None
    try:
        config = json.loads(text)
    except (TypeError, ValueError):
        return None
    return config if isinstance(config, dict) else None

@app.get("/api/rooms")
def list_rooms():
    return [room_geometry.get_room(room_id) for room_id in room_geometry.ROOMS]

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "WiFiMap API", "model_ready": False}

@app.get("/api/projects")
def list_projects():
    with get_db() as conn:
        rows = conn.execute("""
            SELECT p.id, p.name, p.created_at, p.floorplan_path, p.room_id,
                   COUNT(m.id) AS measurement_count
            FROM projects p
            LEFT JOIN measurements m ON m.project_id = p.id
            GROUP BY p.id
            ORDER BY p.created_at DESC
        """).fetchall()
    return [dict(row) for row in rows]

@app.get("/api/projects/{project_id}/room")
def read_room_config(project_id: str):
    if not project_exists(project_id):
        raise HTTPException(status_code=404, detail="项目不存在。")
    config = get_project_room_config(project_id)
    return {"configured": config is not None, "config": config}

@app.put("/api/projects/{project_id}/room")
def update_room_config(project_id: str, payload: dict):
    if not project_exists(project_id):
        raise HTTPException(status_code=404, detail="项目不存在。")
    try:
        width = float(payload.get("width_m"))
        depth = float(payload.get("depth_m"))
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="请提供有效的房间长和宽（米）。")
    if not (0.5 <= width <= 100.0 and 0.5 <= depth <= 100.0):
        raise HTTPException(status_code=422, detail="房间长、宽必须在 0.5–100 m 之间。")
    x_from_right = bool(payload.get("x_from_right", True))

    outline = payload.get("outline")
    if outline is not None:
        if not isinstance(outline, list) or len(outline) < 3:
            raise HTTPException(status_code=422, detail="房间轮廓至少需要 3 个顶点。")
        try:
            outline = [[float(point[0]), float(point[1])] for point in outline]
        except (TypeError, ValueError, IndexError):
            raise HTTPException(status_code=422, detail="房间轮廓顶点格式应为 [x, y]。")
        if not room_geometry.is_simple_polygon(outline):
            raise HTTPException(status_code=422, detail="房间轮廓自相交，请检查顶点顺序。")

    image_box = payload.get("image_box")
    if image_box:
        relative, file_path = project_floorplan(project_id)
        if file_path is None:
            raise HTTPException(status_code=422, detail="请先上传户型图，再框选房间区域。")
        try:
            image_box = room_geometry.validate_image_box(image_box, file_path)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    config = {
        "width_m": round(width, 4),
        "depth_m": round(depth, 4),
        "x_from_right": x_from_right,
        "outline": outline,
        "image_box": image_box,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        room_geometry.room_from_config(config)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    with get_db() as conn:
        conn.execute(
            "UPDATE projects SET room_config_json = ? WHERE id = ?",
            (json.dumps(config, ensure_ascii=False), project_id),
        )
    return {"configured": True, "config": config}

@app.post("/api/projects")
def create_project(payload: dict):
    name = str(payload.get("name", "")).strip()
    if not name:
        raise HTTPException(status_code=422, detail="项目名称不能为空。")
    room_id = str(payload.get("room_id", "room1"))
    if room_id not in {"room1", "room2"}:
        raise HTTPException(status_code=422, detail="room_id 只能是 room1 或 room2。")
    project_id = uuid4().hex[:12]
    created_at = datetime.now(timezone.utc).isoformat()
    with get_db() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, created_at, room_id) VALUES (?, ?, ?, ?)",
            (project_id, name, created_at, room_id)
        )
    return {"id": project_id, "name": name, "created_at": created_at, "room_id": room_id}

@app.post("/api/projects/{project_id}/floorplan")
async def upload_floorplan(project_id: str, file: UploadFile = File(...)):
    if not project_exists(project_id):
        raise HTTPException(status_code=404, detail="项目不存在。")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise HTTPException(status_code=400, detail="户型图片仅支持 PNG、JPG、JPEG、WEBP。")
    saved_name = f"{project_id}_{uuid4().hex[:8]}{suffix}"
    destination = UPLOAD_DIR / saved_name
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传文件为空。")
    destination.write_bytes(content)
    relative_path = f"/uploads/{saved_name}"
    with get_db() as conn:
        conn.execute("UPDATE projects SET floorplan_path = ? WHERE id = ?",
                     (relative_path, project_id))
    return {"floorplan_url": relative_path, "file_name": file.filename}

@app.post("/api/projects/{project_id}/measurements")
async def upload_measurement(
    project_id: str,
    file: UploadFile = File(...),
    ap_x: float = Form(...),
    ap_y: float = Form(...),
    frequency_ghz: float = Form(2.4),
):
    if not project_exists(project_id):
        raise HTTPException(status_code=404, detail="项目不存在。")
    original_name = file.filename or "rssi_data"
    suffix = Path(original_name).suffix.lower()
    if suffix not in {".csv", ".xlsx", ".xlsm", ".xls"}:
        raise HTTPException(status_code=400, detail="RSSI 数据仅支持 CSV 或 Excel 文件。")

    measurement_id = uuid4().hex[:12]
    saved_name = f"{project_id}_{measurement_id}{suffix}"
    destination = MEASUREMENT_DIR / saved_name
    destination.write_bytes(await file.read())

    try:
        points, source_format = load_rssi_file(destination, original_name)
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"RSSI 文件解析失败：{exc}")

    if not points:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="文件中没有找到有效 RSSI 测量点。")

    values = [point["rssi_dbm"] for point in points]
    created_at = datetime.now(timezone.utc).isoformat()
    points_json = json.dumps(points, ensure_ascii=False)

    with get_db() as conn:
        conn.execute("""
            INSERT INTO measurements
            (id, project_id, file_name, file_path, ap_x, ap_y, frequency_ghz,
             point_count, rssi_min, rssi_max, source_format, points_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            measurement_id, project_id, original_name, str(destination),
            ap_x, ap_y, frequency_ghz, len(points), min(values), max(values),
            source_format, points_json, created_at
        ))

    return {
        "measurement_id": measurement_id,
        "file_name": original_name,
        "ap": {"x": ap_x, "y": ap_y},
        "frequency_ghz": frequency_ghz,
        "point_count": len(points),
        "rssi_min": min(values),
        "rssi_max": max(values),
        "source_format": source_format,
        "preview": points[:100],
        "created_at": created_at,
    }

@app.get("/api/projects/{project_id}/measurements")
def list_measurements(project_id: str):
    if not project_exists(project_id):
        raise HTTPException(status_code=404, detail="项目不存在。")
    with get_db() as conn:
        rows = conn.execute("""
            SELECT id, file_name, ap_x, ap_y, frequency_ghz, point_count,
                   rssi_min, rssi_max, source_format, created_at
            FROM measurements WHERE project_id = ?
            ORDER BY created_at DESC
        """, (project_id,)).fetchall()
    return [dict(row) for row in rows]

@app.get("/api/projects/{project_id}/measurements/{measurement_id}/points")
def list_measurement_points(project_id: str, measurement_id: str):
    """Full RSSI point list for one batch (the import response only previews 100)."""
    if not project_exists(project_id):
        raise HTTPException(status_code=404, detail="项目不存在。")
    row = get_measurement_row(project_id, measurement_id)
    if row is None:
        raise HTTPException(status_code=404, detail="测量批次不存在。")
    points = parse_points(row["points_json"])
    return {
        "measurement_id": measurement_id,
        "file_name": row["file_name"],
        "ap": {"x": row["ap_x"], "y": row["ap_y"]},
        "frequency_ghz": row["frequency_ghz"],
        "point_count": len(points),
        "points": points,
    }

@app.get("/api/projects/{project_id}/measurements/{measurement_id}/preview")
def preview_heatmap(
    project_id: str,
    measurement_id: str,
    room: str | None = None,
    cell_size: float = 0.1,
    power: float = 4.0,
    model: str = "idw",
):
    """Heatmap preview: IDW by default, optional 9-channel U-Net experiment."""
    if model not in {"idw", "unet"}:
        raise HTTPException(status_code=422, detail="model 只能是 idw 或 unet。")
    if not project_exists(project_id):
        raise HTTPException(status_code=404, detail="项目不存在。")
    row = get_measurement_row(project_id, measurement_id)
    if row is None:
        raise HTTPException(status_code=404, detail="测量批次不存在。")

    config = get_project_room_config(project_id)
    if config:
        try:
            room_info = room_geometry.room_from_config(config)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"项目房间标定无效：{exc}")
    else:
        project_row = get_project_row(project_id)
        room_key = room
        if not room_key and project_row is not None:
            room_key = project_row["room_id"] if "room_id" in project_row.keys() else "room1"
        room_key = room_key or "room1"
        try:
            room_info = room_geometry.get_room(room_key)
        except KeyError:
            raise HTTPException(status_code=422, detail=f"未知房间 '{room_key}'，可选 room1 / room2。")

    points = parse_points(row["points_json"])
    if not points:
        raise HTTPException(status_code=400, detail="该批次没有有效 RSSI 点。")
    try:
        if model == "unet":
            if not model_service.available():
                raise HTTPException(status_code=503, detail="U-Net 权重未安装。")
            grid = model_service.predict_grid(
                points,
                room_info,
                row["ap_x"],
                row["ap_y"],
                cell_size,
            )
        else:
            grid = idw_grid(
                points,
                room_info["outline"],
                room_info["width_m"],
                room_info["depth_m"],
                cell_size,
                power,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"热力图计算失败：{exc}")

    relative, file_path = project_floorplan(project_id)
    image = None
    if file_path is not None:
        calibration = None
        if config and config.get("image_box"):
            calibration = room_geometry.calibration_from_box(
                config["image_box"], file_path, room_info
            )
        elif not (config and config.get("image_box")):
            calibration = room_geometry.calibrate_floorplan(file_path, room_info)
        if not calibration:
            calibration = room_geometry.fallback_calibration(file_path, room_info)
        if calibration:
            image = {"url": relative, **calibration}

    if model == "unet":
        method = "unet_v2_feature_fusion"
        method_label = "U-Net v2 实验（9 通道，3–8 点，跨房间未验证）"
        is_model_prediction = True
        disclaimer = "U-Net 实验预测：合成+L 形训练，跨户型/换 AP 未验证；默认请用 IDW。"
    else:
        method = "inverse_distance_weighting"
        method_label = f"IDW（幂 {power:g}，网格 {cell_size:g} m）"
        is_model_prediction = False
        disclaimer = "插值预览，不是 U-Net 预测；房间外不着色。"

    return {
        "status": "preview",
        "method": method,
        "method_label": method_label,
        "is_model_prediction": is_model_prediction,
        "disclaimer": disclaimer,
        "configured": bool(config),
        "measurement": {
            "id": measurement_id,
            "file_name": row["file_name"],
            "source_format": row["source_format"],
            "point_count": len(points),
            "ap": {"x": row["ap_x"], "y": row["ap_y"]},
            "frequency_ghz": row["frequency_ghz"],
        },
        "room": room_info,
        "grid": grid,
        "color_scale": {
            "min_dbm": float(round(grid["data_min_dbm"] - 1.0)),
            "max_dbm": float(round(grid["data_max_dbm"] + 1.0)),
            "unit": "dBm",
        },
        "stats": {
            "data_min_dbm": grid["data_min_dbm"],
            "data_max_dbm": grid["data_max_dbm"],
        },
        "model_input": (
            {
                "used": grid.get("input_points"),
                "max_points": grid.get("max_input_points", 8),
                "note": "U-Net 只使用最多 8 个点，以匹配 3–8 点训练预算；IDW 使用全部点。",
            }
            if model == "unet"
            else None
        ),
        "points": points,
        "image": image,
    }

@app.delete("/api/projects/{project_id}/measurements/{measurement_id}")
def delete_measurement(project_id: str, measurement_id: str):
    if not project_exists(project_id):
        raise HTTPException(status_code=404, detail="项目不存在。")
    row = get_measurement_row(project_id, measurement_id)
    if row is None:
        raise HTTPException(status_code=404, detail="测量批次不存在。")
    with get_db() as conn:
        conn.execute(
            "DELETE FROM measurements WHERE id = ? AND project_id = ?",
            (measurement_id, project_id),
        )
    remove_stored_file(MEASUREMENT_DIR, row["file_path"])
    return {"deleted": measurement_id, "file_removed": True}

@app.delete("/api/projects/{project_id}/room")
def delete_room_config(project_id: str):
    if not project_exists(project_id):
        raise HTTPException(status_code=404, detail="项目不存在。")
    with get_db() as conn:
        conn.execute("UPDATE projects SET room_config_json = NULL WHERE id = ?", (project_id,))
    return {"configured": False, "config": None}

@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str):
    row = get_project_row(project_id)
    if row is None:
        raise HTTPException(status_code=404, detail="项目不存在。")
    with get_db() as conn:
        measurement_files = [
            item["file_path"]
            for item in conn.execute(
                "SELECT file_path FROM measurements WHERE project_id = ?", (project_id,)
            ).fetchall()
        ]
        conn.execute("DELETE FROM measurements WHERE project_id = ?", (project_id,))
        conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
    for file_path in measurement_files:
        remove_stored_file(MEASUREMENT_DIR, file_path)
    if row["floorplan_path"]:
        remove_stored_file(UPLOAD_DIR, row["floorplan_path"])
    return {"deleted": project_id, "removed_measurements": len(measurement_files)}

@app.post("/api/projects/{project_id}/predict")
def predict(project_id: str):
    if not project_exists(project_id):
        raise HTTPException(status_code=404, detail="项目不存在。")
    if not model_service.available():
        raise HTTPException(status_code=503, detail="U-Net 权重未安装。")
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM measurements WHERE project_id = ? ORDER BY created_at DESC LIMIT 1",
            (project_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=400, detail="当前项目还没有测量批次。")

    config = get_project_room_config(project_id)
    if config:
        try:
            room_info = room_geometry.room_from_config(config)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"项目房间标定无效：{exc}")
    else:
        project_row = get_project_row(project_id)
        room_key = "room1"
        if project_row is not None:
            room_key = project_row["room_id"] if "room_id" in project_row.keys() else "room1"
        room_info = room_geometry.get_room(room_key)

    points = parse_points(row["points_json"])
    if not points:
        raise HTTPException(status_code=400, detail="该批次没有有效 RSSI 点。")
    try:
        grid = model_service.predict_grid(points, room_info, row["ap_x"], row["ap_y"], 0.1)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"U-Net 推理失败：{exc}")
    return {
        "status": "ok",
        "method": "unet_v2_feature_fusion",
        "method_label": "U-Net v2 实验（9 通道，3–8 点，跨房间未验证）",
        "is_model_prediction": True,
        "measurement_id": row["id"],
        "model_input": {
            "used": grid.get("input_points"),
            "max_points": grid.get("max_input_points", 8),
        },
        "room": room_info,
        "grid": grid,
        "points": points,
    }
