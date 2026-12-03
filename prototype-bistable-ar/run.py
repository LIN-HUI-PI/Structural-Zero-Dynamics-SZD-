"""End-to-end exploratory adapter from a bistable time series to SZD roots."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
DETECTOR_SOURCE = ROOT.parent / "detector-v0.1" / "src"
sys.path.insert(0, str(DETECTOR_SOURCE))

from szd_detector import DetectorConfig, detect  # noqa: E402


def rhs(state: float, forcing: float) -> float:
    return state - state**3 + forcing


def simulate(duration: float, dt: float, initial: float, forcing_max: float) -> tuple[np.ndarray, ...]:
    time = np.arange(round(duration / dt) + 1) * dt
    forcing = forcing_max * time / duration
    state = np.empty_like(time)
    state[0] = initial
    for index in range(len(time) - 1):
        u0, u1 = forcing[index : index + 2]
        um = (u0 + u1) / 2
        x = state[index]
        k1 = rhs(x, u0)
        k2 = rhs(x + dt * k1 / 2, um)
        k3 = rhs(x + dt * k2 / 2, um)
        k4 = rhs(x + dt * k3, u1)
        state[index + 1] = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return time, forcing, state


def ar_design(series: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    target = series[order:]
    predictors = np.column_stack([series[order-lag : -lag] for lag in range(1, order + 1)])
    return predictors, target


def ar_roots(series: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centered = series - series.mean()
    scale = centered.std()
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("window variance is too small for AR fitting")
    normalized = centered / scale
    predictors, target = ar_design(normalized, order)
    coefficients, *_ = np.linalg.lstsq(predictors, target, rcond=None)
    fitted = predictors @ coefficients
    residuals = target - fitted
    roots = np.roots(np.r_[1.0, -coefficients])
    return roots, predictors, residuals


def bootstrap_root_sigma(
    roots: np.ndarray,
    predictors: np.ndarray,
    residuals: np.ndarray,
    samples: int,
    rng: np.random.Generator,
) -> float:
    deviations = []
    # Fixed-design residual bootstrap. Refit each perturbed target, then align roots
    # to the observed root set before estimating per-coordinate displacement.
    observed_target = _reconstruct_target(predictors, roots) + residuals
    fitted = observed_target - residuals
    pool = residuals - residuals.mean()
    for _ in range(samples):
        target = fitted + rng.choice(pool, size=len(pool), replace=True)
        boot_coefficients, *_ = np.linalg.lstsq(predictors, target, rcond=None)
        boot_roots = np.roots(np.r_[1.0, -boot_coefficients])
        row, column = linear_sum_assignment(abs(roots[:, None] - boot_roots[None, :]))
        aligned = np.empty_like(boot_roots)
        aligned[row] = boot_roots[column]
        deviations.extend(aligned - roots)
    displacement = np.asarray(deviations)
    return max(float(np.sqrt(np.mean(abs(displacement) ** 2) / 2)), 1e-6)


def _reconstruct_target(predictors: np.ndarray, roots: np.ndarray) -> np.ndarray:
    coefficients = -np.poly(roots).real[1:]
    return predictors @ coefficients


def adapter_windows(
    observed: np.ndarray,
    time: np.ndarray,
    order: int,
    width: int,
    stride: int,
    bootstrap_samples: int,
    rng: np.random.Generator,
) -> list[dict[str, object]]:
    windows = []
    for end in range(width, len(observed) + 1, stride):
        series = observed[end-width:end]
        roots, predictors, residuals = ar_roots(series, order)
        sigma = bootstrap_root_sigma(roots, predictors, residuals, bootstrap_samples, rng)
        windows.append({"time": float(time[end-1]), "roots": roots, "sigma": sigma})
    return windows


def evaluate_scenario(name: str, settings: dict, config: dict, rng: np.random.Generator) -> tuple[list, list, dict]:
    time, forcing, state = simulate(
        config["duration"], config["dt"], config["initial_state"], settings["forcing_max"]
    )
    observed = state + config["observation_noise"] * rng.standard_normal(len(state))
    windows = adapter_windows(
        observed,
        time,
        config["ar_order"],
        config["window_points"],
        config["stride_points"],
        config["bootstrap_samples"],
        rng,
    )
    detector_settings = dict(config["detector"])
    detector_settings["closing_band"] = tuple(detector_settings["closing_band"])
    detector_settings["snapshot_delta"] = config["stride_points"] * config["dt"]
    detector = DetectorConfig(**detector_settings)
    evaluations = []
    for previous, current in zip(windows[:-1], windows[1:]):
        sigma = max(float(previous["sigma"]), float(current["sigma"]))
        result = detect(current["roots"], previous["roots"], sigma, detector)
        evaluations.append({
            "scenario": name,
            "time": current["time"],
            "status": result.status.value,
            "pair": "" if result.pair is None else f"{result.pair[0]}-{result.pair[1]}",
            "tau_estimate": "" if result.tau_estimate is None else result.tau_estimate,
            "reason": result.reason,
            "sigma_roots": sigma,
            "pool_pairs": result.pool_pairs,
            "candidate_pairs": result.candidate_pairs,
            "good_pairs": result.good_pairs,
        })
    crossing = np.flatnonzero(state >= 0)
    transition_time = float(time[crossing[0]]) if len(crossing) else None
    alert_times = [row["time"] for row in evaluations if row["status"] == "ALERT"]
    first_alert = float(alert_times[0]) if alert_times else None
    summary = {
        "scenario": name,
        "forcing_max": settings["forcing_max"],
        "transition_time_x_crosses_zero": transition_time,
        "first_alert_time": first_alert,
        "lead_time_to_transition": (
            transition_time - first_alert
            if transition_time is not None and first_alert is not None and first_alert <= transition_time
            else None
        ),
        "alerts_before_transition": sum(
            row["status"] == "ALERT" and transition_time is not None and row["time"] < transition_time
            for row in evaluations
        ),
        "status_counts": dict(Counter(row["status"] for row in evaluations)),
        "reason_counts": dict(Counter(row["reason"] for row in evaluations)),
        "windows": len(evaluations),
    }
    timeseries = [
        {"scenario": name, "time": t, "forcing": u, "state": x, "observed": y}
        for t, u, x, y in zip(time, forcing, state, observed, strict=True)
    ]
    return timeseries, evaluations, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_svg(path: Path, timeseries: list[dict], windows: list[dict], summaries: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    colors = {"NONE": "#9aa0a6", "UNCERTAIN": "#e6a700", "ALERT": "#d93025"}
    for axis, name in zip(axes, ("transition", "control"), strict=True):
        series = [row for row in timeseries if row["scenario"] == name]
        evaluated = [row for row in windows if row["scenario"] == name]
        summary = next(row for row in summaries if row["scenario"] == name)
        axis.plot([r["time"] for r in series], [r["state"] for r in series], label="state x(t)", color="#174ea6")
        axis.plot([r["time"] for r in series], [r["forcing"] for r in series], label="forcing u(t)", color="#188038", alpha=.8)
        for status in colors:
            selected = [r for r in evaluated if r["status"] == status]
            axis.scatter([r["time"] for r in selected], [-1.35] * len(selected), s=9, color=colors[status], label=status)
        if summary["transition_time_x_crosses_zero"] is not None:
            axis.axvline(summary["transition_time_x_crosses_zero"], color="black", linestyle="--", label="x crosses 0")
        axis.set_title(name)
        axis.set_ylabel("state / forcing")
        axis.set_ylim(-1.55, 1.55)
        axis.grid(alpha=.2)
    axes[-1].set_xlabel("time")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=6)
    figure.tight_layout(rect=(0, 0, 1, .93))
    figure.savefig(path, format="svg")
    plt.close(figure)


def main() -> None:
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    root_seed = np.random.SeedSequence(config["seed"])
    timeseries, evaluations, summaries = [], [], []
    for (name, settings), seed in zip(config["scenarios"].items(), root_seed.spawn(len(config["scenarios"])), strict=True):
        ts, ev, summary = evaluate_scenario(name, settings, config, np.random.default_rng(seed))
        timeseries.extend(ts)
        evaluations.extend(ev)
        summaries.append(summary)
    write_csv(output / "timeseries.csv", timeseries)
    write_csv(output / "windows.csv", evaluations)
    (output / "summary.json").write_text(json.dumps({"config": config, "scenarios": summaries}, indent=2) + "\n", encoding="utf-8")
    plot_svg(output / "overview.svg", timeseries, evaluations, summaries)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()

