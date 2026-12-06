from pathlib import Path
from typing import Any
import math
import pandas as pd

X_ALIASES = {"x", "x_m", "x(m)", "x坐标", "x坐标(m)"}
Y_ALIASES = {"y", "y_m", "y(m)", "y坐标", "y坐标(m)"}
RSSI_ALIASES = {
    "rssi", "rssi_dbm", "rssi(dbm)", "rssi_corrected_dbm",
    "rssi_corrected", "signal", "signal_dbm", "信号强度", "rssi值"
}

def _norm(value: Any) -> str:
    return str(value).strip().lower().replace(" ", "")

def _numeric(value: Any):
    try:
        number = float(value)
        if math.isnan(number):
            return None
        return number
    except (TypeError, ValueError):
        return None

def _to_dbm(value: Any):
    number = _numeric(value)
    if number is None:
        return None
    # Project convention confirmed by the user:
    # positive RSSI values represent missing minus signs.
    return -abs(number) if number > 0 else number

def _find_long_columns(df: pd.DataFrame):
    columns = {_norm(col): col for col in df.columns}
    x_col = next((columns[a] for a in X_ALIASES if a in columns), None)
    y_col = next((columns[a] for a in Y_ALIASES if a in columns), None)

    # Prefer an already corrected dBm column when present.
    rssi_col = None
    for alias in ("rssi_corrected_dbm", "rssi_dbm", "rssi_corrected", "rssi", "signal_dbm", "signal", "rssi值", "信号强度"):
        if alias in columns:
            rssi_col = columns[alias]
            break
    if x_col is not None and y_col is not None and rssi_col is not None:
        return x_col, y_col, rssi_col
    return None

def _parse_long(df: pd.DataFrame, columns):
    x_col, y_col, rssi_col = columns
    points = []
    for _, row in df.iterrows():
        x = _numeric(row[x_col])
        y = _numeric(row[y_col])
        rssi = _to_dbm(row[rssi_col])
        if x is None or y is None or rssi is None:
            continue
        points.append({"x": x, "y": y, "rssi_dbm": rssi})
    return points

def _parse_matrix(df: pd.DataFrame):
    # Matrix convention: first row contains X coordinates;
    # first column contains Y coordinates.
    if df.shape[0] < 2 or df.shape[1] < 2:
        return []

    x_values = [_numeric(v) for v in df.iloc[0, 1:].tolist()]
    points = []
    for row_index in range(1, df.shape[0]):
        y = _numeric(df.iloc[row_index, 0])
        if y is None:
            continue
        values = df.iloc[row_index, 1:].tolist()
        for x, value in zip(x_values, values):
            rssi = _to_dbm(value)
            if x is None or rssi is None:
                continue
            points.append({"x": x, "y": y, "rssi_dbm": rssi})
    return points

def load_rssi_file(path: Path, filename: str):
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, header=0)
        columns = _find_long_columns(df)
        if columns:
            points = _parse_long(df, columns)
            if points:
                return points, "long"
        # Re-read as a headerless matrix if it wasn't long format.
        matrix = pd.read_csv(path, header=None)
        points = _parse_matrix(matrix)
        if points:
            return points, "matrix"
        raise ValueError("无法识别 CSV 格式。请使用 x_m,y_m,rssi_dbm 长表，或 X/Y 矩阵格式。")

    if suffix in {".xlsx", ".xlsm", ".xls"}:
        excel = pd.ExcelFile(path)
        # Prefer the normalized long-table sheet created by the project's data workflow.
        preferred = ["RSSI长表", "RSSI长表 ", "rssi_long"]
        ordered = sorted(excel.sheet_names, key=lambda name: 0 if name in preferred else 1)
        for sheet in ordered:
            df = pd.read_excel(path, sheet_name=sheet)
            columns = _find_long_columns(df)
            if columns:
                points = _parse_long(df, columns)
                if points:
                    return points, f"long:{sheet}"
        for sheet in excel.sheet_names:
            matrix = pd.read_excel(path, sheet_name=sheet, header=None)
            points = _parse_matrix(matrix)
            if points:
                return points, f"matrix:{sheet}"
        raise ValueError("Excel 中没有识别到 RSSI 长表或矩阵表。")
    raise ValueError("仅支持 .csv、.xlsx、.xlsm、.xls 文件。")
