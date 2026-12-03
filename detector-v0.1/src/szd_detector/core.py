"""Two-snapshot Structural Zero Dynamics collision detector.

This module implements detectors A-D from SZD Experiment Protocol v0.1.
It assumes that complex zeros have already been extracted from the source
system. It does not infer zeros from raw biomedical, model, or market data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


class Status(str, Enum):
    NONE = "NONE"
    UNCERTAIN = "UNCERTAIN"
    ALERT = "ALERT"


@dataclass(frozen=True)
class DetectorConfig:
    """Frozen v0.1 detector settings.

    ``variant`` chooses A, B, C, or D. A and B use the isolated time
    estimate. C and D use the environmental time correction. B and D also
    enforce the eta gate.
    """

    variant: str = "D"
    alpha: float = 0.5
    warning_horizon: float = 0.06
    snapshot_delta: float = 0.04
    g_min: float = 2.0
    closing_band: tuple[float, float] = (0.5, 1.5)
    eta_max: float = 0.2
    q_domain: float = 0.9

    def __post_init__(self) -> None:
        variant = self.variant.upper()
        object.__setattr__(self, "variant", variant)
        if variant not in {"A", "B", "C", "D"}:
            raise ValueError("variant must be A, B, C, or D")
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        if self.warning_horizon <= 0 or self.snapshot_delta <= 0:
            raise ValueError("warning_horizon and snapshot_delta must be positive")
        if self.g_min < 0 or self.eta_max < 0:
            raise ValueError("g_min and eta_max must be non-negative")
        low, high = self.closing_band
        if not np.isfinite([low, high]).all() or low > high:
            raise ValueError("closing_band must contain finite low <= high")
        if not 0 < self.q_domain < 1:
            raise ValueError("q_domain must be between zero and one")


@dataclass(frozen=True)
class PairDiagnostics:
    pair: tuple[int, int]
    tau_iso: float
    tau_corrected: float
    tau_estimate: float
    W: float
    s_W: float
    G: float
    eta: float
    q_real: float
    q_imag: float
    rho: float | None
    s_rho: float | None
    closing_state: str
    in_pool: bool
    candidate: bool
    good: bool
    fallback: str | None


@dataclass(frozen=True)
class DetectionResult:
    status: Status
    variant: str
    pair: tuple[int, int] | None
    tau_estimate: float | None
    reason: str
    observed_current: int
    observed_previous: int
    pool_pairs: int
    candidate_pairs: int
    good_pairs: int
    selected: PairDiagnostics | None
    pairs: tuple[PairDiagnostics, ...]
    config: DetectorConfig

    def to_dict(self, include_pairs: bool = False) -> dict[str, Any]:
        output: dict[str, Any] = {
            "status": self.status.value,
            "variant": self.variant,
            "pair": list(self.pair) if self.pair is not None else None,
            "tau_estimate": self.tau_estimate,
            "reason": self.reason,
            "observed_current": self.observed_current,
            "observed_previous": self.observed_previous,
            "pool_pairs": self.pool_pairs,
            "candidate_pairs": self.candidate_pairs,
            "good_pairs": self.good_pairs,
            "selected": _diagnostic_dict(self.selected),
            "config": asdict(self.config),
        }
        if include_pairs:
            output["pairs"] = [_diagnostic_dict(pair) for pair in self.pairs]
        return output


def _diagnostic_dict(value: PairDiagnostics | None) -> dict[str, Any] | None:
    if value is None:
        return None
    output = asdict(value)
    output["pair"] = list(value.pair)
    return output


def _as_complex_roots(values: Iterable[complex], name: str) -> np.ndarray:
    try:
        roots = np.asarray(list(values), dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional sequence of complex roots") from exc
    if roots.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.isfinite(roots.real).all() or not np.isfinite(roots.imag).all():
        raise ValueError(f"{name} must contain only finite roots")
    return roots


def _pair_features(
    current: np.ndarray,
    previous: np.ndarray,
    sigma: float,
    config: DetectorConfig,
) -> dict[str, np.ndarray]:
    left, right = np.triu_indices(len(current), 1)
    gap = current[left] - current[right]
    squared = gap * gap
    W = squared.real
    var_W = 8 * np.abs(gap) ** 2 * sigma**2 + 16 * sigma**4
    s_W = np.sqrt(var_W)

    offsets = current[:, None] - current[None, :]
    inverse = np.zeros_like(offsets)
    np.divide(1, offsets, out=inverse, where=~np.eye(len(current), dtype=bool))
    environment = np.sum(inverse[left] * inverse[right], axis=1)
    q = squared * environment / 2
    eta = np.abs(q)

    tau_iso = W / (8 * config.alpha)
    tau_corrected = tau_iso.copy()
    regular = (eta > 1e-12) & (eta < config.q_domain)
    tau_corrected[regular] *= (-np.log(1 - q[regular]) / q[regular]).real

    rho = np.full(len(left), np.nan)
    s_rho = np.full(len(left), np.nan)
    if len(previous) >= 2:
        recent, past = linear_sum_assignment(np.abs(current[:, None] - previous[None, :]))
        matching = np.full(len(current), -1, dtype=int)
        matching[recent] = past
        past_left, past_right = matching[left], matching[right]
        matched = (past_left >= 0) & (past_right >= 0)
        old_gap = previous[past_left[matched]] - previous[past_right[matched]]
        old_W = (old_gap * old_gap).real
        old_var_W = 8 * np.abs(old_gap) ** 2 * sigma**2 + 16 * sigma**4
        denominator = 8 * config.alpha * config.snapshot_delta
        rho[matched] = (W[matched] - old_W) / -denominator
        s_rho[matched] = np.sqrt(var_W[matched] + old_var_W) / denominator

    return {
        "left": left,
        "right": right,
        "W": W,
        "s_W": s_W,
        "G": np.abs(gap) / sigma,
        "q": q,
        "eta": eta,
        "tau_iso": tau_iso,
        "tau_corrected": tau_corrected,
        "rho": rho,
        "s_rho": s_rho,
    }


def detect(
    current_roots: Sequence[complex],
    previous_roots: Sequence[complex],
    sigma: float,
    config: DetectorConfig | None = None,
    *,
    include_pairs: bool = False,
) -> DetectionResult:
    """Evaluate one pair of unordered root snapshots.

    Root indices in the result refer to ``current_roots``. The function does
    not receive a label, a collision time, or root identities.
    """

    config = config or DetectorConfig()
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    current = _as_complex_roots(current_roots, "current_roots")
    previous = _as_complex_roots(previous_roots, "previous_roots")

    if len(current) < 2:
        return DetectionResult(
            status=Status.UNCERTAIN,
            variant=config.variant,
            pair=None,
            tau_estimate=None,
            reason="fewer_than_two_current_roots",
            observed_current=len(current),
            observed_previous=len(previous),
            pool_pairs=0,
            candidate_pairs=0,
            good_pairs=0,
            selected=None,
            pairs=(),
            config=config,
        )

    feature = _pair_features(current, previous, sigma, config)
    low, high = config.closing_band
    lower = feature["rho"] - 2 * feature["s_rho"]
    upper = feature["rho"] + 2 * feature["s_rho"]
    rejected = (upper < low) | (lower > high)
    closing_ok = (lower >= low) & (upper <= high)

    corrected = config.variant in {"C", "D"}
    eta_gated = config.variant in {"B", "D"}
    tau = feature["tau_corrected"] if corrected else feature["tau_iso"]
    pool = (
        (feature["tau_iso"] < 2 * config.warning_horizon)
        & (feature["W"] > -2 * feature["s_W"])
    )
    candidate = pool & (tau < config.warning_horizon) & ~rejected
    good = candidate & closing_ok & (feature["G"] >= config.g_min)
    if eta_gated:
        good &= feature["eta"] <= config.eta_max

    diagnostics = tuple(
        _build_diagnostics(k, feature, tau, pool, candidate, good, low, high, config)
        for k in range(len(feature["left"]))
    )
    pool_count = int(pool.sum())
    candidate_count = int(candidate.sum())
    good_count = int(good.sum())

    if good_count:
        selected_index = int(np.argmin(np.where(good, tau, np.inf)))
        selected = diagnostics[selected_index]
        return DetectionResult(
            status=Status.ALERT,
            variant=config.variant,
            pair=selected.pair,
            tau_estimate=float(tau[selected_index]),
            reason="eligible_pair_with_smallest_tau",
            observed_current=len(current),
            observed_previous=len(previous),
            pool_pairs=pool_count,
            candidate_pairs=candidate_count,
            good_pairs=good_count,
            selected=selected,
            pairs=diagnostics if include_pairs else (),
            config=config,
        )

    if candidate_count:
        reason = _uncertain_reason(feature, candidate, closing_ok, config)
        status = Status.UNCERTAIN
    else:
        reason = "no_pair_passed_candidate_checks"
        status = Status.NONE
    return DetectionResult(
        status=status,
        variant=config.variant,
        pair=None,
        tau_estimate=None,
        reason=reason,
        observed_current=len(current),
        observed_previous=len(previous),
        pool_pairs=pool_count,
        candidate_pairs=candidate_count,
        good_pairs=0,
        selected=None,
        pairs=diagnostics if include_pairs else (),
        config=config,
    )


def _uncertain_reason(
    feature: dict[str, np.ndarray],
    candidate: np.ndarray,
    closing_ok: np.ndarray,
    config: DetectorConfig,
) -> str:
    if np.any(candidate & np.isnan(feature["rho"])):
        return "candidate_has_unknown_snapshot_matching"
    if np.any(candidate & ~closing_ok):
        return "candidate_closing_interval_not_contained"
    if np.any(candidate & (feature["G"] < config.g_min)):
        return "candidate_below_noise_ratio_threshold"
    if config.variant in {"B", "D"} and np.any(candidate & (feature["eta"] > config.eta_max)):
        return "candidate_failed_eta_gate"
    return "candidate_failed_one_or_more_gates"


def _build_diagnostics(
    index: int,
    feature: dict[str, np.ndarray],
    tau: np.ndarray,
    pool: np.ndarray,
    candidate: np.ndarray,
    good: np.ndarray,
    low: float,
    high: float,
    config: DetectorConfig,
) -> PairDiagnostics:
    rho = feature["rho"][index]
    s_rho = feature["s_rho"][index]
    if np.isnan(rho):
        closing_state = "unknown"
    elif rho + 2 * s_rho < low or rho - 2 * s_rho > high:
        closing_state = "rejected"
    elif rho - 2 * s_rho >= low and rho + 2 * s_rho <= high:
        closing_state = "ok"
    else:
        closing_state = "overlap"

    eta = feature["eta"][index]
    fallback = None
    if config.variant in {"C", "D"}:
        if eta <= 1e-12:
            fallback = "small_q_limit"
        elif eta >= config.q_domain:
            fallback = "outside_q_domain"

    return PairDiagnostics(
        pair=(int(feature["left"][index]), int(feature["right"][index])),
        tau_iso=float(feature["tau_iso"][index]),
        tau_corrected=float(feature["tau_corrected"][index]),
        tau_estimate=float(tau[index]),
        W=float(feature["W"][index]),
        s_W=float(feature["s_W"][index]),
        G=float(feature["G"][index]),
        eta=float(eta),
        q_real=float(feature["q"][index].real),
        q_imag=float(feature["q"][index].imag),
        rho=None if np.isnan(rho) else float(rho),
        s_rho=None if np.isnan(s_rho) else float(s_rho),
        closing_state=closing_state,
        in_pool=bool(pool[index]),
        candidate=bool(candidate[index]),
        good=bool(good[index]),
        fallback=fallback,
    )
