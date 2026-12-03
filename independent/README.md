# Independent re-implementation from specification (ChatGPT) and cross-comparison

Status: exploratory. The implementer used SZD_Core_Spec_v0.1 and SZD_Experiment_Protocol_v0.1 only (own generator, labelling, observation model, detectors A-D, calibration, bootstrap); own seeds (calibration 721049, test 3862407, bootstrap 930851). Files here: independent_test_metrics.csv and independent_decisions.md (as delivered), cross_compare.csv (comparison with the original per_system_counts.csv, produced by Claude).

Comparison method: original pooled-over-N estimates with 1000-replicate system bootstrap (systems resampled within each N), matched on scenario, sigma, p_miss, detector, metric (480 comparable rows; scenarios A, B, C, D, E1, E2, AF, BF; metrics hit, false_alarm, wrong_pair, unc_pos, unc_neg, miss; detectors A, B(eta_max 0.2), C, D(eta_max 0.2)).

## Result

- Independent calibration selected g_min 2, band [0.5, 1.5], eta_max 0.2: identical to the original calibration.
- 95% intervals overlap in 476 of 480 rows (99.2%); the independent point estimate lies inside the original interval in 462 rows (96.3%); the original point estimate lies inside the independent interval in 450 rows (93.8%).
- Non-overlapping rows (4): scenario B, sigma 0.001, detectors A and C, unc_pos (original 0.0007 / 0.0010, independent 0.0075 / 0.0092); scenario C, sigma 0.001, detectors A and C, unc_neg (original 0.0196 / 0.0253, independent 0.0083 / 0.0116). Absolute differences below 1.2 percentage points; cause not determined.
- Directions agree: eta gate lowers false alarm and wrong pair and raises UNCERTAIN (B, D vs A, C); time correction (C) leaves hit and false alarm nearly unchanged; zero hits at sigma 0.05 and in scenario F in both implementations; no alerts on D, E1, E2 (no positives).
- Scenario B, sigma 0.001, detector A: hit 0.918 (independent) vs 0.910 (original); false alarm 0.115 vs 0.097.

## Limits

- Both implementations follow the same protocol, including the pool condition W > -2 s_W; agreement shows the protocol is sufficient to reproduce the results, not that its design choices are optimal.
- Point estimates are not byte-comparable; only interval agreement is claimed. Scenario D, E1, E2 have no positives, so only false-alarm and UNCERTAIN rates are compared.
- Findings concern simulations of real-rooted polynomials under heat flow with complex Gaussian noise, two snapshots.
