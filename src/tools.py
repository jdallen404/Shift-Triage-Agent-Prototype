"""The tools the agent can call. The agent never sees the dataset's failure labels."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from data import MODE_NAMES, MODES, READINGS

UNITS = {"air_temp_k": "K", "process_temp_k": "K", "rpm": "rpm", "torque_nm": "Nm", "tool_wear_min": "min"}


def build_shift(test_df: pd.DataFrame, size: int, failures: int, seed: int) -> pd.DataFrame:
    """Sample a shift of machines from the held-out test set.

    The real failure rate is about 3%, so a random 50-machine shift often has one
    failure or none. `failures` sets how many known failures go in so the handoff
    has something to show. The README discloses this.
    """
    rng = np.random.default_rng(seed)
    fail = test_df[test_df["failure"] == 1]
    ok = test_df[test_df["failure"] == 0]
    n_fail = min(failures, len(fail))
    pick_f = fail.iloc[rng.choice(len(fail), n_fail, replace=False)]
    pick_o = ok.iloc[rng.choice(len(ok), size - n_fail, replace=False)]
    return pd.concat([pick_f, pick_o]).sample(frac=1, random_state=seed).reset_index(drop=True)


@dataclass
class TriageTools:
    shift: pd.DataFrame
    bundle: dict
    fleet: pd.DataFrame  # training data, used only for "how unusual is this reading"
    proposals: list = field(default_factory=list)

    def __post_init__(self):
        X = self.shift[self.bundle["features"]]
        self.shift = self.shift.assign(risk=self.bundle["detector"].predict_proba(X)[:, 1])
        for m in MODES:
            self.shift[f"p_{m}"] = self.bundle["diagnosers"][m].predict_proba(X)[:, 1]

    # ---- tool implementations ------------------------------------------------
    def _row(self, machine_id: int) -> pd.Series:
        hit = self.shift[self.shift["machine_id"] == int(machine_id)]
        if hit.empty:
            raise ValueError(f"Machine {machine_id} is not on this shift.")
        return hit.iloc[0]

    def get_shift_overview(self) -> dict:
        t = self.bundle["threshold"]
        ranked = self.shift.sort_values("risk", ascending=False)
        flagged = ranked[ranked["risk"] >= t]
        return {
            "machines_on_shift": len(self.shift),
            "alert_threshold": round(t, 2),
            "flagged_count": len(flagged),
            "flagged": [
                {"machine_id": int(r.machine_id), "quality": r.quality, "risk": round(float(r.risk), 3)}
                for r in flagged.itertuples()
            ],
            "next_highest_not_flagged": [
                {"machine_id": int(r.machine_id), "risk": round(float(r.risk), 3)}
                for r in ranked[ranked["risk"] < t].head(3).itertuples()
            ],
        }

    def get_machine_readings(self, machine_id: int) -> dict:
        r = self._row(machine_id)
        out = {"machine_id": int(r.machine_id), "product_quality": r.quality, "readings": {}}
        for c in READINGS + ["temp_diff_k", "power_w"]:
            pct = float((self.fleet[c] < r[c]).mean() * 100)
            out["readings"][c] = {
                "value": round(float(r[c]), 1),
                "unit": UNITS.get(c, "K" if c == "temp_diff_k" else "W"),
                "fleet_percentile": round(pct),
            }
        return out

    def diagnose_machine(self, machine_id: int) -> dict:
        r = self._row(machine_id)
        probs = {m: round(float(r[f"p_{m}"]), 3) for m in MODES}
        top = max(probs, key=probs.get)
        return {
            "machine_id": int(r.machine_id),
            "failure_risk": round(float(r.risk), 3),
            "mode_probabilities": {MODE_NAMES[m]: p for m, p in probs.items()},
            "most_likely_mode": MODE_NAMES[top],
            "most_likely_mode_code": top,
        }

    def propose_work_order(self, machine_id: int, failure_mode: str, action: str, priority: str) -> dict:
        self._row(machine_id)
        wo = {
            "machine_id": int(machine_id),
            "failure_mode": failure_mode,
            "action": action,
            "priority": priority,
            "status": "pending_approval",
        }
        self.proposals.append(wo)
        return {"queued": True, "note": "Queued for human approval. Nothing is created until a person approves.", **wo}

    # ---- dispatch -------------------------------------------------------------
    def call(self, name: str, args: dict) -> str:
        fn = {
            "get_shift_overview": self.get_shift_overview,
            "get_machine_readings": self.get_machine_readings,
            "diagnose_machine": self.diagnose_machine,
            "propose_work_order": self.propose_work_order,
        }[name]
        return json.dumps(fn(**args))


TOOL_SCHEMAS = [
    {
        "name": "get_shift_overview",
        "description": "List every machine on this shift whose predicted failure risk is at or above the alert threshold, plus the three highest-risk machines just below it.",
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        "strict": True,
    },
    {
        "name": "get_machine_readings",
        "description": "Sensor readings for one machine, each with its percentile against the plant fleet (99 means higher than 99% of machines).",
        "input_schema": {
            "type": "object",
            "properties": {"machine_id": {"type": "integer"}},
            "required": ["machine_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "diagnose_machine",
        "description": "Model-estimated probability of each failure mode (tool wear, heat dissipation, power, overstrain) for one machine.",
        "input_schema": {
            "type": "object",
            "properties": {"machine_id": {"type": "integer"}},
            "required": ["machine_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "propose_work_order",
        "description": "Queue a maintenance work order for human approval. It is not created until a person approves it.",
        "input_schema": {
            "type": "object",
            "properties": {
                "machine_id": {"type": "integer"},
                "failure_mode": {"type": "string", "enum": ["TWF", "HDF", "PWF", "OSF"]},
                "action": {"type": "string", "description": "One-sentence recommended maintenance action."},
                "priority": {"type": "string", "enum": ["high", "medium", "low"]},
            },
            "required": ["machine_id", "failure_mode", "action", "priority"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]
