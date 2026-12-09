# Results

Held-out test set: 2,000 machines the models never saw in training. Synthetic public data.

| Measure | Engineered features | Raw readings only |
| --- | --- | --- |
| Recall (failures caught) | 87% (59 of 68) | 81% (55 of 68) |
| Precision (flags that were real) | 92% (59 of 64) | 54% (55 of 102) |
| False alarms | 5 | 47 |
| ROC AUC | 0.982 | 0.981 |

**Failure-mode accuracy:** the top predicted cause was a true cause for 100% of the 67 test failures with a known mode.

| Mode | Test cases | Named correctly |
| --- | --- | --- |
| TWF | 7 | 7 |
| HDF | 26 | 26 |
| PWF | 15 | 15 |
| OSF | 20 | 20 |

## Agent shift run

- Shift: 50 machines, 5 known failures (enriched; see README).
- Work orders proposed: 5; on machines that really failed: 4.
- Real failures on the shift that got a work order: 4 of 5.
- Handoff written in 25 seconds (claude-opus-5-5 mode).
