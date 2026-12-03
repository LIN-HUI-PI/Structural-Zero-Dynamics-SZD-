# SZD Detector v0.1

SZD Detector v0.1 evaluates two unordered snapshots of observed complex zeros and returns one of three states:

- `NONE` — no pair passed the candidate checks.
- `UNCERTAIN` — a possible pair exists, but one or more reliability gates are unresolved or unmet.
- `ALERT` — at least one pair passes every gate. The pair with the smallest estimated time is selected.

This package implements detectors A–D from `SZD_Experiment_Protocol_v0.1.md`. Its default frozen settings are `g_min=2`, closing band `[0.5, 1.5]`, and `eta_max=0.2`.

## Boundary

The input must already be complex zeros. This package does not extract zeros from biomedical measurements, model internals, financial series, or other raw data. A domain adapter must define that transformation and its validation separately.

An `ALERT` is a detector output under the v0.1 numerical protocol. It is not proof of a physical transition, real-world irreversibility, or an event in a domain system.

## Install

```bash
python -m pip install -e .
```

## Python API

```python
from szd_detector import DetectorConfig, detect

current = [-0.2 + 0j, 0.2 + 0j]
previous = [-0.282842712474619 + 0j, 0.282842712474619 + 0j]

result = detect(
    current,
    previous,
    sigma=1e-6,
    config=DetectorConfig(variant="D"),
)

print(result.status.value)  # ALERT
print(result.pair)          # (0, 1)
print(result.tau_estimate)  # approximately 0.04
```

The returned pair indices always refer to the order of `current_roots`.

## JSON command line

Roots may be represented as `[real, imag]`, `{ "re": real, "im": imag }`, or a real number.

```bash
szd-detect examples/quadratic_alert.json
python -m szd_detector examples/quadratic_alert.json --include-pairs
cat examples/quadratic_alert.json | szd-detect
```

Important output fields include the selected root pair, `tau_estimate`, the reason for the state, feature values, gate results, and the exact configuration used.

## Variants

| Variant | Time estimate | Environmental gate |
|---|---|---|
| A | isolated `tau_iso` | none |
| B | isolated `tau_iso` | `eta <= eta_max` |
| C | corrected `tau_cor` | none |
| D | corrected `tau_cor` | `eta <= eta_max` |

For C and D, `fallback` records whether the isolated estimate was retained because coupling was in the small-q limit or outside the correction domain.

## Test

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests cover all four variants on the exact quadratic case, missing current roots, missing previous matching, a non-candidate pair, validation failures, and command-line JSON output.

