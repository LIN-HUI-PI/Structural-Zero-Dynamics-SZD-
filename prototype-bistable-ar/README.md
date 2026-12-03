# Bistable AR-root adapter prototype

This exploratory prototype tests an end-to-end interface:

```text
bistable time series -> rolling AR(4) polynomial -> complex roots -> SZD Detector v0.1
```

It runs two frozen scenarios under

```text
dx/dt = x - x^3 + u(t)
```

- `transition`: forcing ramps from 0 to 0.5 and the state crosses zero.
- `control`: forcing ramps from 0 to 0.3 and remains on the initial branch.

Each rolling window is centered and standardized, fitted with an AR(4) model, and converted to the four roots of its characteristic polynomial. A fixed-design residual bootstrap estimates root-coordinate noise. Consecutive root sets are passed to detector D.

## Run

From the repository root:

```bash
python prototype-bistable-ar/run.py
PYTHONPATH=prototype-bistable-ar python -m unittest discover -s prototype-bistable-ar/tests -v
```

Outputs are written to `results/`:

- `summary.json` — transition time, first alert, lead time, and state counts.
- `windows.csv` — every detector decision and reason.
- `timeseries.csv` — forcing, latent state, and noisy observation.
- `overview.svg` — visual comparison of the transition and control runs.

## Interpretation boundary

The AR characteristic roots are an explicit adapter choice. They are not the polynomial-heat-flow roots used to calibrate SZD Detector v0.1. Detector time estimates therefore do not yet have a validated physical-time interpretation in this prototype. Results test interface feasibility and expose distribution mismatch. They do not establish cross-domain prediction, real-world irreversibility, or a biomedical, model, or financial warning method.

The configuration was fixed before viewing the detector results. No threshold is changed after running the two scenarios.

## Frozen first result

The transition run crossed zero at `t=38.42`. Detector D produced no alerts in either scenario. It returned 170 `UNCERTAIN` and 10 `NONE` windows for the transition run, and 177 `UNCERTAIN` and 3 `NONE` windows for the control. Every uncertain window failed because its closing interval was not fully contained in the frozen `[0.5, 1.5]` band.

This is a negative transfer result. The AR-root adapter creates valid numerical root snapshots, but the closing behavior calibrated under polynomial heat flow did not transfer directly to this bistable AR representation. The result is retained without retuning the detector.

