# Raw-data manifest

These files were copied without decompression or recomputation from the frozen SZD v0.1 snapshot merged at source commit `41f2d90a739323b1241944dfcd828da3b8576d71`.

Git blob SHA is a content-derived identifier. The SHA values below were checked during import; the target blobs match the source blobs.

| File | Bytes | Git blob SHA |
|---|---:|---|
| `raw/original/blind-collision-detection/windows_raw.csv.gz` | 1,747,798 | `ab0d98ecad0e647b874d25c890251c95201b53bc` |
| `raw/original/eta-ablation/windows_raw.csv.gz` | 2,188,041 | `b8aabe1bcffc3d9c284729d7f95f1abd44986515` |
| `raw/original/eta-ablation/pair_level_E.csv.gz` | 486,575 | `7076c3b493bffab0797554fdf4a1bdd974ab2b43` |
| `raw/common-windows/observations.jsonl.gz` | 6,147,846 | `f3e880ec3f1db24877f9a931ae12029c27e45137` |
| `raw/common-windows/outputs.jsonl.gz` | 307,386 | `74cb87c11c8204b26d969d552b8c9a1cfc62f810` |
| `raw/common-windows/system_spec.jsonl.gz` | 5,383 | `d599e9818344946c2b540aeda8f18ab8388358b3` |
| `raw/common-windows/truth.jsonl.gz` | 86,220 | `9677d441b0e4ec6c19616eccf3a49e1f78dc4d3f` |
| `raw/independent-labeling-gemini/labels.jsonl.gz` | 79,724 | `7de6842105ae2e5b3d6466803175c3438f0b6e53` |

## Interpretation

- `windows_raw.csv.gz` files are window-level detector outputs from the historical implementation.
- `common-windows/` contains system specifications, noisy observations, ground truth, and detector outputs used for matched comparisons.
- `independent-labeling-gemini/` is an independently produced labelling artifact and is identified by provenance; it is not silently merged with the principal truth file.
- Files under `independent/crosscheck-2026-12-03/` contain a separate implementation, its outputs, and its own `SHA256SUMS`.

No raw file should be treated as a mathematical proof. Detector outcomes depend on the frozen observation model and thresholds.
