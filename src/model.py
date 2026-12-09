"""Train the failure-risk detector and the failure-mode diagnoser.

Run: python src/model.py
Writes artifacts/models.joblib and artifacts/splits.joblib.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from data import ENG_FEATURES, MODES, find_csv, load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
SEED = 42


def make_clf() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=SEED
    )


def split(df):
    """60% train, 20% validation (threshold tuning), 20% test (reported results)."""
    train, rest = train_test_split(df, test_size=0.4, stratify=df["failure"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["failure"], random_state=SEED)
    return train, val, test


def pick_threshold(y_true, proba, beta: float = 2.0) -> float:
    """Pick the threshold with the best F-beta on validation data.

    beta=2 weights recall twice as much as precision: a missed failure means
    unplanned downtime, while a false alarm costs one inspection.
    """
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = proba >= t
        tp = int((pred & (y_true == 1)).sum())
        fp = int((pred & (y_true == 0)).sum())
        fn = int((~pred & (y_true == 1)).sum())
        if tp == 0:
            continue
        p, r = tp / (tp + fp), tp / (tp + fn)
        f = (1 + beta**2) * p * r / (beta**2 * p + r)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def train(df, features=ENG_FEATURES):
    train_df, val_df, test_df = split(df)
    detector = make_clf().fit(train_df[features], train_df["failure"])
    threshold = pick_threshold(val_df["failure"].to_numpy(), detector.predict_proba(val_df[features])[:, 1])
    diagnosers = {m: make_clf().fit(train_df[features], train_df[m]) for m in MODES}
    bundle = {"features": features, "detector": detector, "threshold": threshold, "diagnosers": diagnosers}
    return bundle, (train_df, val_df, test_df)


def main() -> None:
    csv = find_csv(ROOT / "data")
    if csv is None:
        sys.exit("No dataset found in data/. Download ai4i2020.csv from UCI (see README).")
    df = load(csv)
    bundle, splits = train(df)
    ART.mkdir(exist_ok=True)
    joblib.dump(bundle, ART / "models.joblib")
    joblib.dump(splits, ART / "splits.joblib")
    tr, va, te = splits
    print(f"Loaded {len(df):,} rows from {csv.name}; {int(df['failure'].sum())} failures.")
    print(f"Train {len(tr):,} / validation {len(va):,} / test {len(te):,}. Threshold {bundle['threshold']:.2f}.")


if __name__ == "__main__":
    main()
