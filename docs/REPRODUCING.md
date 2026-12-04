# Reproducing SZD v0.1

The executable tool preserves the v0.1 experiment definitions. It does not add the proposed AR-zero, hysteresis, or discriminant experiments.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Fast validation

```bash
szd info
szd quickcheck
```

## Full experiment

Calibration must finish before test. The calibration command creates `frozen.json`; the test command verifies the source and interpretation hashes before using it.

```bash
OPENBLAS_NUM_THREADS=1 szd run calibration --output szd-output --workers 6
OPENBLAS_NUM_THREADS=1 szd run test --output szd-output --workers 6
szd verify --output szd-output
```

The complete run is computationally expensive. GitHub Actions intentionally runs unit tests and `quickcheck`, not the full hundreds-of-thousands-window experiment. Frozen full outputs remain under `raw/`, `results/`, and `independent/`.

## Frozen values

| Item | Value |
|---|---|
| `g_min` | 2 |
| `band` | `[0.5, 1.5]` |
| `eta_max` | 0.2 |
| calibration seed | 721049 |
| test seed | 3862407 |
| bootstrap seed | 930851 |

Calibration and test systems are generated from independent seed roots. Test execution refuses to start without the calibration freeze file.
