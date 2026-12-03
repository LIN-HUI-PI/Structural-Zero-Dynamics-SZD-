# Independent review record: full-scale reproduction (commit 0d8d445)

Reviewer: ChatGPT. Recorded 2026-11-30. Status: exploratory. Numbers below are the reviewer's report; not re-run here.

## Scope of the independent implementation

Rewritten by the reviewer: observed-root matching, feature computation, threshold calibration, alert decision.
Reused from the original: system generation, ground-truth labelling, summary/report scripts.
The decision rules (including the pool condition W > -2 sW that admits negative observed tau_iso) follow the specification as clarified after the common-window comparison (5213ebf); they were not independently rediscovered.

## Results

| Check | Result |
|---|---|
| Blind collision detection, 392,489 windows | pass; calibration and window outputs byte-identical |
| eta ablation, 651,224 windows | pass; calibration, window outputs, per-system counts byte-identical |
| 25,240 common windows (B, N = 4,6,8, sigma = 0.05, p_miss = 0) | pass; classifications and selected pairs identical for 4 bands x 4 detectors; max tau_est difference ~4.77e-17 |
| pair_level_E.csv.gz | not byte-identical; difference only in imQ_true, max ~4.79e-17 (floating-point summation order); classifications and summaries identical |
| Detector A, band [0.1, 2.0] | 138 hits, 569 false alarms, 127 wrong pairs; same as original |

Reviewer's artifact: SZD-0d8d445-independent-implementation.zip (code, rerun outputs, per-file comparison log).

## Interpretation limits

- Establishes reproducibility and fidelity of implementation to the specification.
- Does not validate system generation or collision ground-truth labelling (shared with the original).
- Does not establish that the detection rules are correct; they are exploratory.
- Earlier independent run with a different pool rule (tau < 0 excluded) gave 121 hits, 33 false alarms, 10 wrong pairs; reproduced by the original code with k = 0 (negative_gate_ablation.py).

## Open

- Independent computation of next-collision time and pair truth per window, compared with the original labels.
- Independent check of the system generator.
