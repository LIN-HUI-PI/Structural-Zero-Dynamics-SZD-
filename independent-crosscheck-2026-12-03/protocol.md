# SZD Experiment Protocol v0.1 (supplement to SZD_Core_Spec_v0.1)

Status: draft, exploratory. Purpose: specify the blind-detection and eta-ablation experiments completely enough for an independent re-implementation from this document and the core spec alone. Detector rules are design decisions, not theorems. Where a choice is not fixed here, the implementer states the choice; no choice may be tuned to match another implementation's results.

## 1. Constants

alpha = 0.5 (unsigned magnitude); T_w = 0.06; Delta = 0.04; dt = 0.01; T_max = 1.0; beta = 0.
Window times: t in {0.04, 0.05, ..., 1.00}. Real-root tolerance for event detection: |Im z| < 1e-6 (the implementer may use a different value and records it).

## 2. Systems (generators)

All systems have initial real simple roots r_0 and signed alpha a (sign = flow direction). Polynomial P_0 = prod (z - r_i); P_t from P_0 by dP/dt = a P''. "Gap" = difference of adjacent sorted roots; generators B, D, and E1/E2 with N > 2 recentre the roots to zero mean; A is symmetric by construction; C is sorted but not recentred; E1/E2 with N = 2 are not recentred.

| Scenario | N | Initial roots | a |
|---|---|---|---|
| A | 2 | +-d/2, d ~ U(0.6, 1.6) | +alpha |
| B | 4, 6, 8 | N-1 gaps i.i.d. U(0.4, 1.2) | +alpha |
| C | 4, 6, 8 | cluster {-s, 0, s}, s ~ U(0.25, 0.4), plus far roots: right side starts at s + U(1.2, 1.6), then successive spacing U(0.5, 1.0); left side starts at -s - U(1.2, 1.6), spacing U(0.5, 1.0); extra = N-3, left gets floor(extra/2), right gets the rest | +alpha |
| D | 2, 4, 6, 8 | as B (N = 2: a single gap U(0.4, 1.2)) | -alpha (backward flow) |
| E1 | 2, 4, 6, 8 | N = 2: roots {0, U(0.2, 0.35)}; N > 2: as B, then one random adjacent gap (uniform index) is replaced by U(0.2, 0.35) by shifting all roots to its right, then recentred | +alpha/200 |
| E2 | 2, 4, 6, 8 | as E1 | -alpha |
| AF, BF | 2 / 4, 6, 8 | as A / as B, with the noise and missing-root settings of scenario F (Section 4) | +alpha |

Backward flow (a < 0) must keep all roots real over [0, T_max].

## 3. Ground truth (labels)

For a system with a > 0: collision events are times at which the number of real roots decreases (a pair of real roots merges and becomes a complex-conjugate pair). Locate by scanning t in [0, T_max + 2 T_w] with step 0.002 and refining by bisection to 1e-12 or better. An event losing 2m real roots involves m pairs: take the real roots just before the event (t_event - 1e-5) sorted ascending and select the m adjacent pairs (k, k+1) with the smallest gaps. For a <= 0 there are no events.
For a window at time t: tau_next = (first event time > t) - t; no later event: tau_next = infinity.
Label: pos if tau_next <= 0.06; amb if 0.06 < tau_next <= 0.12 (excluded from every statistic and not given to any detector); neg otherwise. The true pair of a pos window is the colliding pair(s) of the next event, identified by root identity.

## 4. Observation model

At window time t the detector receives two snapshots: roots at t and at t - Delta. Each true root is independently missing with probability p_miss in each snapshot. Each observed root receives independent complex Gaussian noise sigma (N(0,1) + i N(0,1)) per snapshot. Each snapshot is passed to the detector as an unordered list (the implementer permutes it randomly and keeps the permutation for scoring only). The detector receives sigma, alpha, T_w, Delta; it receives no pair, no collision time, no label, no index correspondence between snapshots.
A trial = one noise realisation of every window time of one system. Windows with fewer than 2 observed roots in the current snapshot are kept: every detector outputs UNCERTAIN for them.

## 5. Detector features (current snapshot z, previous snapshot z')

For every pair of observed roots (i, j) of the current snapshot:
- d = z_i - z_j; w = d^2; W = Re w; var_W = 8 |d|^2 sigma^2 + 16 sigma^4; s_W = sqrt(var_W); G = |d| / sigma.
- A_ij = sum over observed k not in {i, j} of 1 / ((z_i - z_k)(z_j - z_k)); q = w A_ij / 2 (complex); eta = |q|.
- tau_iso = W / (8 alpha). tau_cor = tau_iso * Re(-ln(1 - q) / q) if 1e-12 < eta < 0.9, else tau_iso (fallback; recorded).
- Snapshot matching: minimum-cost assignment between z and z' with cost |z_a - z'_b| (requires at least 2 roots in z'). A pair is matchable if both its roots are matched. For matchable pairs: d' = z'_{m(i)} - z'_{m(j)}; W' = Re d'^2; rho = (W - W') / (-8 alpha Delta); s_rho = sqrt(var_W + var_W') / (8 alpha Delta). Otherwise rho = NaN.

## 6. Detectors (shared base thresholds g_min, band [lo, hi]; eta_max per variant)

Candidate pool: tau_iso < 2 T_w and W > -2 s_W (this deliberately admits small negative observed Re d^2 as noise tolerance).
Closing check, per pair: reject if rho + 2 s_rho < lo or rho - 2 s_rho > hi; ok if rho - 2 s_rho >= lo and rho + 2 s_rho <= hi; otherwise unknown (including rho = NaN).
Variant A: tau_est = tau_iso. B: A plus eta <= eta_max. C: tau_est = tau_cor (no eta gate). D: tau_cor plus eta <= eta_max.
Candidates: pool and tau_est < T_w and not rejected. Good: candidate and closing ok and G >= g_min and (variant gate). Output: ALERT(pair with smallest tau_est among good) if any good; else UNCERTAIN if any candidate; else NONE.

## 7. Calibration (phase 1) and test (phase 2)

Phase 1 and phase 2 use different systems and independent random seeds chosen by the implementer; thresholds are frozen before phase 2.
Phase 1: scenario cells as in the table of Section 8 with sigma in {1e-3, 1e-2, 3e-2}, p_miss = 0, plus scenario F cells (A: N = 2; B: N = 4, 6, 8) with (sigma, p_miss) in {(0.01, 0.2), (0.03, 0.2)}; 5 systems x 6 trials per cell.
Base grid: g_min in {2, 3, 5, 8} x band in {[0.5, 1.5], [0.3, 2.0], [0.7, 1.3]}. Choose by maximising J = hit - 10 x false-alarm for variant A over all phase-1 pos/neg windows (hit = ALERT with correct pair among pos windows; false alarm = ALERT among neg windows); ties: first in grid order encountered with strict improvement above 1e-12. Then, base frozen, choose eta_max in {0.05, 0.1, 0.2, 0.5, 1.0} by maximising J for variant B (same tie rule); variant D uses the same eta_max.
Phase 2: sigma in {1e-3, 1e-2, 5e-2} with p_miss = 0, plus scenario F cells (A: N = 2; B: N = 4, 6, 8) with (sigma, p_miss) in {(0.05, 0.2), (0.05, 0.4), (0.1, 0.2), (0.1, 0.4)}; 12 systems x 8 trials per cell.

## 8. Scenario cells (phase 1 and phase 2, p_miss = 0)

A: N = 2. B: N = 4, 6, 8. C: N = 4, 6, 8. D: N = 2, 4, 6, 8. E1: N = 2, 4, 6, 8. E2: N = 2, 4, 6, 8.

## 9. Metrics and statistics

- hit = ALERT with correct pair / pos windows; wrong pair = ALERT with incorrect pair / pos windows; unc_pos = UNCERTAIN / pos; miss = NONE / pos.
- false alarm = ALERT / neg windows; unc_neg = UNCERTAIN / neg.
- Missing observations stay in all denominators; post-collision windows are not excluded; amb windows are excluded.
- Uncertainty: 95% percentile bootstrap (>= 2000 resamples) over systems (the system is the independent unit), per scenario/sigma/p_miss group.

## 10. Reporting

For each detector and group: the metrics of Section 9 with intervals; the calibrated thresholds; the fallback frequency of tau_cor; every ambiguity encountered with the interpretation adopted. No threshold may be changed after phase 2 is seen. Agreement with another implementation is judged by whether point estimates fall inside the other's bootstrap interval and by the direction of the A-to-B-to-C-to-D differences, not by byte equality.
