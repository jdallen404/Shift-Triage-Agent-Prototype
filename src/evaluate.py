"""Score the detector and diagnoser on the held-out test set (2,000 machines).

Run: python src/evaluate.py   (after src/model.py)
Writes results/results.json and results/results.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from data import MODES, RAW_FEATURES  # noqa: E402
from model import train  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def detection_metrics(bundle, test_df) -> dict:
    X, y = test_df[bundle["features"]], test_df["failure"].to_numpy()
    proba = bundle["detector"].predict_proba(X)[:, 1]
    pred = proba >= bundle["threshold"]
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    return {
        "test_machines": len(y),
        "real_failures": int(y.sum()),
        "flagged": int(pred.sum()),
        "caught": tp,
        "missed": fn,
        "false_alarms": fp,
        "recall": round(tp / (tp + fn), 3),
        "precision": round(tp / (tp + fp), 3),
        "roc_auc": round(float(roc_auc_score(y, proba)), 3),
        "threshold": round(bundle["threshold"], 2),
    }


def diagnosis_metrics(bundle, test_df) -> dict:
    """On real failures that have a known mode, is the top predicted mode one of the true ones?"""
    rows = test_df[test_df[MODES].sum(axis=1) > 0]
    X = rows[bundle["features"]]
    probs = np.column_stack([bundle["diagnosers"][m].predict_proba(X)[:, 1] for m in MODES])
    top = np.array(MODES)[probs.argmax(axis=1)]
    correct = [bool(rows.iloc[i][top[i]] == 1) for i in range(len(rows))]
    by_mode = {}
    for m in MODES:
        mask = rows[m].to_numpy() == 1
        by_mode[m] = {"cases": int(mask.sum()), "named_correctly": int(np.array(correct)[mask].sum())}
    return {"failures_with_known_mode": len(rows), "top_mode_accuracy": round(float(np.mean(correct)), 3), "by_mode": by_mode}


def main() -> None:
    bundle = joblib.load(ROOT / "artifacts/models.joblib")
    train_df, val_df, test_df = joblib.load(ROOT / "artifacts/splits.joblib")
    full = __import__("pandas").concat([train_df, val_df, test_df])
    raw_bundle, _ = train(full.sort_index(), features=RAW_FEATURES)  # same split, raw readings only

    results = {
        "detection": detection_metrics(bundle, test_df),
        "detection_raw_readings_only": detection_metrics(raw_bundle, test_df),
        "diagnosis": diagnosis_metrics(bundle, test_df),
    }
    run_file = ROOT / "output/run.json"
    if run_file.exists():
        results["agent_run"] = json.loads(run_file.read_text())

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))

    d, r, g = results["detection"], results["detection_raw_readings_only"], results["diagnosis"]
    md = [
        "# Results",
        "",
        "Held-out test set: 2,000 machines the models never saw in training. Synthetic public data.",
        "",
        "| Measure | Engineered features | Raw readings only |",
        "| --- | --- | --- |",
        f"| Recall (failures caught) | {d['recall']:.0%} ({d['caught']} of {d['real_failures']}) | {r['recall']:.0%} ({r['caught']} of {r['real_failures']}) |",
        f"| Precision (flags that were real) | {d['precision']:.0%} ({d['caught']} of {d['flagged']}) | {r['precision']:.0%} ({r['caught']} of {r['flagged']}) |",
        f"| False alarms | {d['false_alarms']} | {r['false_alarms']} |",
        f"| ROC AUC | {d['roc_auc']} | {r['roc_auc']} |",
        "",
        f"**Failure-mode accuracy:** the top predicted cause was a true cause for {g['top_mode_accuracy']:.0%} of the {g['failures_with_known_mode']} test failures with a known mode.",
        "",
        "| Mode | Test cases | Named correctly |",
        "| --- | --- | --- |",
    ] + [f"| {m} | {v['cases']} | {v['named_correctly']} |" for m, v in g["by_mode"].items()]
    if "agent_run" in results:
        a = results["agent_run"]
        md += [
            "",
            "## Agent shift run",
            "",
            f"- Shift: {a['shift_size']} machines, {a['known_failures_on_shift']} known failures (enriched; see README).",
            f"- Work orders proposed: {a['proposed']}; on machines that really failed: {a['proposed_on_real_failures']}.",
            f"- Real failures on the shift that got a work order: {a['failures_with_work_order']} of {a['known_failures_on_shift']}.",
            f"- Handoff written in {a['seconds']:.0f} seconds ({a['mode']} mode).",
        ]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
