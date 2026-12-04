# Structural Zero Dynamics (SZD)｜結構零點動力學

Structural Zero Dynamics studies the motion and collision of zeros of finite-degree polynomials under polynomial heat flow, together with a blind, abstaining collision-warning framework.

結構零點動力學研究有限次多項式在熱流演化下的零點運動與碰撞，並測試能否從有噪聲、可能缺根且沒有身分對應的兩張根快照中，提前辨識碰撞。

## Current scope｜現行範圍

- Exact finite-degree polynomial heat-flow solution and simple-zero dynamics.
- Exact quadratic collision model.
- Conditional square-root asymptotic law for an isolated double-root collision.
- Blind detectors A–D, calibration/test separation, system-level bootstrap evaluation.
- Independent reimplementation and cross-check records.

The repository does **not** claim:

- a proof or disproof of the Riemann hypothesis;
- a universal theory of zeros for all models;
- a general theorem for simultaneous collisions of three or more roots;
- physical irreversibility or a universal phase transition;
- that detector thresholds are laws of physics.

本庫不宣稱證明或否證黎曼猜想，也不將數值閘門的反應當作 SZD 的物理結論。

## Frozen v0.1 documents｜凍結文件

- [Core specification](specs/SZD_Core_Spec_v0.1.md)
- [Experiment protocol](specs/SZD_Experiment_Protocol_v0.1.md)
- [Research summary](reports/Structural_Zero_Dynamics_SZD_研究總整理_v0.1.md)
- [Independent reproduction record](reports/independent_review_chatgpt_full_reproduction_2026-11-30.md)

## Repository layout｜目錄

```text
specs/                  frozen mathematical and experimental specifications
reports/                research summary, interpretations, and review records
independent/            independent reimplementation decisions and comparisons
results/                calibration/test metrics and bootstrap intervals
raw/                    raw window-level outputs (imported without modification)
src/                    executable implementations
```

## Executable detector｜可執行偵測器

[SZD Detector v0.1](detector-v0.1/) provides a Python API and JSON command-line tool for evaluating two unordered complex-zero snapshots. It returns `NONE`, `UNCERTAIN`, or `ALERT`, together with the selected pair, estimated time, gate diagnostics, and the frozen configuration. The detector requires zeros as input; domain-specific raw-data adapters remain separate research work.

## End-to-end adapter prototype｜端到端轉換原型

The [bistable AR-root prototype](prototype-bistable-ar/) connects a controlled nonlinear time series to rolling AR(4) characteristic roots and then to SZD Detector v0.1. Its first frozen run is a negative transfer result: the simulated transition occurred, while detector D issued no alerts because the AR-root closing intervals did not satisfy the heat-flow-calibrated closing band. The thresholds were retained without post-result tuning.

## Calibration reported in v0.1

```text
g_min   = 2
band    = [0.5, 1.5]
eta_max = 0.2
```

Calibration and test used different systems and random seeds. Thresholds were frozen before test evaluation.

## Executable tool｜可執行工具

Python 3.10 or newer is required.

```bash
git clone https://github.com/LIN-HUI-PI/Structural-Zero-Dynamics-SZD-.git
cd Structural-Zero-Dynamics-SZD-
python -m pip install -e .
```

Run the fast checks and inspect the frozen configuration:

```bash
szd info
szd quickcheck
```

Run the complete frozen experiment in the required order:

```bash
OPENBLAS_NUM_THREADS=1 szd run calibration --output szd-output --workers 6
OPENBLAS_NUM_THREADS=1 szd run test --output szd-output --workers 6
szd verify --output szd-output
```

The test phase refuses to start unless calibration has already created `frozen.json`. Full instructions are in [Reproducing SZD v0.1](docs/REPRODUCING.md).

## Reproducibility status

The main historical implementation and a separate ChatGPT reimplementation were compared. The independent implementation rewrote observed-root matching, feature computation, calibration, and detector decisions. Shared system generation and ground-truth labelling are explicitly identified as a remaining dependency in the earlier review record; later artifacts are retained separately rather than described as stronger evidence than they provide.

## Authorship and AI collaboration

Research direction and repository stewardship: **Lin Hui-Pi (林慧碧), NOIRÉA Research**.

AI systems assisted with mathematical checking, implementation, experimental execution, review, and documentation. Their outputs are recorded by role and must not be treated as independent human peer review.

## License

Unless a file states otherwise, documentation and data in this repository are released under [CC BY 4.0](LICENSE.md). Third-party reuse must preserve attribution and must not imply validation beyond the stated scope.
