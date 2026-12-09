# Shift Downtime Triage Agent (prototype)

A small agentic AI prototype on **public, synthetic** predictive-maintenance data. A model flags machines likely to fail, a second model estimates the likely failure mode, and an agent drafts a shift handoff and proposes work orders. **A person approves every work order before it is created.**

This is a learning prototype, not a production system.

## How it works

1. **Detect:** a gradient-boosted classifier scores each machine's failure risk from its sensor readings. The alert threshold is tuned on a validation set to favor recall (F2 score), because a missed failure costs more than an extra inspection.
2. **Diagnose:** one classifier per failure mode (tool wear, heat dissipation, power, overstrain) estimates which mode is most likely.
3. **Draft:** an agent (Claude, via the Anthropic API with tool use) calls four tools: shift overview, machine readings, diagnosis, and propose work order. It writes a one-page handoff for the supervisor.
4. **Approve:** the script asks a person to approve or dismiss each proposed work order. Approved ones go to `output/work_orders.csv`; dismissed ones are logged to `output/feedback_dismissed.csv` as feedback.

The agent never sees the failure labels. They are used only to score the results afterward.

## Sample run

A run with Claude (claude-opus-5-5). The agent calls its tools, proposes five work orders, writes the shift handoff in about 25 seconds, and then a person approves each work order. Note that it flagged its own weakest diagnosis (machine 2493) as uncertain and set it to "inspect first" at medium priority. That machine turned out to be the run's one false alarm.

![Claude shift run with tool calls, handoff and approval prompts](docs/claude-run.png)

## Results

Held-out test set of 2,000 machines the models never saw in training:

| Measure | Result |
| --- | --- |
| Recall: real failures caught | 87% (59 of 68) |
| Precision: flags that were real failures | 92% (59 of 64) |
| False alarms | 5 of 2,000 machines |
| Failure-mode accuracy, on real failures | 100% (67 of 67 with a known mode) |

**What it misses:** 7 of the 9 missed failures were tool-wear failures, and the model caught none of the 7 tool-wear failures in the test set. In this data, tool wear fails at a random point between 200 and 240 minutes of wear, so readings alone can't time it. A real plant would handle this with a wear-based replacement schedule, not a model.

Adding three physics-based features (temperature difference, mechanical power, tool wear x torque) cut false alarms from 47 to 5 compared with raw readings alone. See `results/results.md`.

**Sample shift (50 machines, 5 known failures):** 5 work orders proposed, 4 on machines that really failed. The miss was a tool-wear failure scored at 1% risk, and the one false alarm was also flagged as tool wear. Tool-wear failures are the hardest to predict in this dataset, which is a useful, honest finding.

**Read these numbers with care.** The dataset is synthetic: its failures were generated from simple rules, so a model can learn them far more easily than it could learn failures in a real plant. Failure-mode accuracy is measured only on machines that really failed, which is an easier task than diagnosing from scratch. Real plant data would be noisier, with missing values, sensor drift, and far rarer failures.

The sample shift is **enriched**: 5 known failures among 50 machines (10%) so the handoff has something to show. The real failure rate is about 3.4%.

## Run it

```bash
pip install -r requirements.txt
python src/model.py                 # train; writes artifacts/
python src/evaluate.py              # test-set results; writes results/
python src/agent.py --offline       # no API needed: same tools, template handoff
python src/agent.py                 # with Claude: needs credentials (below)
python src/evaluate.py              # re-run to add the agent run to results/
```

Options for `agent.py`: `--shift-size 50 --failures 5 --seed 7 --approve ask|all|none`.

**Credentials for Claude mode:** run `ant auth login` (browser sign-in to a Claude Console account), or set `ANTHROPIC_API_KEY`. One shift run makes a handful of API calls; cost should be well under a dollar (estimate).

## Files

| Path | What it is |
| --- | --- |
| `src/data.py` | Loads the CSV and builds features |
| `src/model.py` | Splits data 60/20/20, trains the detector and diagnosers |
| `src/tools.py` | The agent's four tools and their schemas |
| `src/agent.py` | Agent loop, offline template, approval step, run scoring |
| `src/evaluate.py` | Test-set metrics and the results report |
| `output/` | Latest shift handoff, work orders, dismissed feedback, run summary |
| `results/` | `results.md` and `results.json` |

## Data credit

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, licensed CC BY 4.0:
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
