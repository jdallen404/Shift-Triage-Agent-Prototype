"""Shift downtime triage agent.

Run:
  python src/agent.py                 # uses Claude (needs credentials, see README)
  python src/agent.py --offline       # no API: same tools, template handoff
Options: --shift-size 50 --failures 5 --seed 7 --approve ask|all|none

Flow: detect (risk model) -> diagnose (failure-mode model) -> draft handoff and
propose work orders -> a person approves or dismisses each one.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).parent))
from data import MODE_NAMES  # noqa: E402
from tools import TOOL_SCHEMAS, TriageTools, build_shift  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
MODEL = "claude-opus-5-5"

SYSTEM = """You are a maintenance triage assistant for a production shift supervisor.
Use the tools to review this shift: get the overview, then for each flagged machine
read its readings and diagnosis. Propose one work order per machine that needs action,
with a one-sentence practical action and a priority. You only propose; a person approves.

Then write the shift handoff in Markdown, under 350 words, with these sections:
## Summary (2 sentences: how many machines, how many flagged, the main risk)
## Machines needing action (a table: machine, risk, likely cause, key reading, action, priority)
## Watch list (machines just below the threshold, one line each)
## Notes (anything uncertain, such as a weak diagnosis)
Use only numbers returned by the tools. Write for a busy supervisor: plain words, no jargon."""


def run_claude(tools: TriageTools) -> str:
    import anthropic

    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": "Review this shift and write the handoff."}]
    for _ in range(40):  # guard against a runaway loop
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            tools=TOOL_SCHEMAS,
            thinking={"type": "adaptive"},
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=messages,
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("The model declined this request.")
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text").strip()
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            try:
                content, is_error = tools.call(block.name, dict(block.input)), False
            except Exception as exc:  # report tool errors back to the model
                content, is_error = str(exc), True
            print(f"  tool: {block.name}({json.dumps(dict(block.input))})")
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    raise RuntimeError("Agent did not finish within 40 turns.")


ACTIONS = {
    "TWF": "Replace the cutting tool and check the wear log.",
    "HDF": "Inspect cooling and airflow; check the air-to-process temperature gap.",
    "PWF": "Check drive and spindle load; confirm speed and torque are in range.",
    "OSF": "Reduce load or replace the worn tool before the next run.",
}


def run_offline(tools: TriageTools) -> str:
    """Same tools, no LLM: a fixed template. Useful without API access."""
    ov = tools.get_shift_overview()
    rows = []
    for m in ov["flagged"]:
        d = tools.diagnose_machine(m["machine_id"])
        rd = tools.get_machine_readings(m["machine_id"])["readings"]
        key = max(rd, key=lambda k: abs(rd[k]["fleet_percentile"] - 50))
        code = d["most_likely_mode_code"]
        prio = "high" if m["risk"] >= 0.9 else "medium"
        tools.propose_work_order(m["machine_id"], code, ACTIONS[code], prio)
        rows.append(
            f"| {m['machine_id']} | {m['risk']:.0%} | {MODE_NAMES[code]} | {key} {rd[key]['value']} {rd[key]['unit']} "
            f"({rd[key]['fleet_percentile']}th pct) | {ACTIONS[code]} | {prio} |"
        )
    watch = [f"- Machine {w['machine_id']}: risk {w['risk']:.0%}" for w in ov["next_highest_not_flagged"]]
    return "\n".join(
        [
            "## Summary",
            f"{ov['machines_on_shift']} machines reviewed; {ov['flagged_count']} flagged at or above {ov['alert_threshold']:.0%} risk.",
            "",
            "## Machines needing action",
            "| Machine | Risk | Likely cause | Key reading | Action | Priority |",
            "| --- | --- | --- | --- | --- | --- |",
            *rows,
            "",
            "## Watch list",
            *watch,
            "",
            "## Notes",
            "Generated in offline mode (template, no language model).",
        ]
    )


def approve(proposals: list, mode: str) -> tuple[list, list]:
    approved, dismissed = [], []
    for wo in proposals:
        if mode == "all":
            ok = True
        elif mode == "none":
            ok = False
        else:
            ans = input(f"Approve work order for machine {wo['machine_id']} ({wo['failure_mode']}, {wo['priority']}): {wo['action']} [y/n] ")
            ok = ans.strip().lower().startswith("y")
        (approved if ok else dismissed).append({**wo, "status": "approved" if ok else "dismissed"})
    return approved, dismissed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--shift-size", type=int, default=50)
    ap.add_argument("--failures", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--approve", choices=["ask", "all", "none"], default="ask")
    args = ap.parse_args()

    bundle = joblib.load(ROOT / "artifacts/models.joblib")
    train_df, _, test_df = joblib.load(ROOT / "artifacts/splits.joblib")
    shift = build_shift(test_df, args.shift_size, args.failures, args.seed)
    tools = TriageTools(shift=shift, bundle=bundle, fleet=train_df)

    start = time.perf_counter()
    handoff = run_offline(tools) if args.offline else run_claude(tools)
    seconds = time.perf_counter() - start

    OUT.mkdir(exist_ok=True)
    (OUT / "shift_handoff.md").write_text(f"# Shift handoff\n\n{handoff}\n")
    print("\n" + handoff + "\n")

    approved, dismissed = approve(tools.proposals, args.approve)
    for name, rows in (("work_orders.csv", approved), ("feedback_dismissed.csv", dismissed)):
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["machine_id", "failure_mode", "action", "priority", "status"])
            w.writeheader()
            w.writerows(rows)

    # Score the run against the labels the agent never saw.
    failed = set(shift.loc[shift["failure"] == 1, "machine_id"].astype(int))
    proposed = {wo["machine_id"] for wo in tools.proposals}
    run = {
        "mode": "offline" if args.offline else MODEL,
        "shift_size": len(shift),
        "known_failures_on_shift": len(failed),
        "proposed": len(proposed),
        "proposed_on_real_failures": len(proposed & failed),
        "failures_with_work_order": len(failed & proposed),
        "approved": len(approved),
        "dismissed": len(dismissed),
        "seconds": round(seconds, 1),
    }
    (OUT / "run.json").write_text(json.dumps(run, indent=2))
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
