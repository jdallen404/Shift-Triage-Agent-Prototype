"""Load the AI4I 2020 dataset and build features.

The CSV comes from the UCI Machine Learning Repository (CC BY 4.0):
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
"""
from __future__ import annotations

import io
import math
import zipfile
from pathlib import Path

import pandas as pd

RENAME = {
    "UDI": "machine_id",
    "Product ID": "product_id",
    "Type": "quality",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "failure",
}
MODES = ["TWF", "HDF", "PWF", "OSF"]
MODE_NAMES = {
    "TWF": "Tool wear failure",
    "HDF": "Heat dissipation failure",
    "PWF": "Power failure",
    "OSF": "Overstrain failure",
}
READINGS = ["air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min"]
RAW_FEATURES = READINGS + ["q_L", "q_M", "q_H"]
# Physics-based features any process engineer would compute. No thresholds from the
# dataset's generation rules are used anywhere in this project.
ENG_FEATURES = RAW_FEATURES + ["temp_diff_k", "power_w", "wear_x_torque"]


def find_csv(data_dir: Path) -> Path | None:
    for pattern in ("ai4i2020.csv", "*.csv", "*.zip"):
        hits = sorted(data_dir.glob(pattern))
        if hits:
            return hits[0]
    return None


def load(path: Path) -> pd.DataFrame:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".csv"))
            df = pd.read_csv(io.BytesIO(zf.read(name)), encoding="utf-8-sig")
    else:
        df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.rename(columns=RENAME)
    for q in ("L", "M", "H"):
        df[f"q_{q}"] = (df["quality"] == q).astype(int)
    df["temp_diff_k"] = df["process_temp_k"] - df["air_temp_k"]
    df["power_w"] = df["torque_nm"] * df["rpm"] * 2 * math.pi / 60
    df["wear_x_torque"] = df["tool_wear_min"] * df["torque_nm"]
    return df
