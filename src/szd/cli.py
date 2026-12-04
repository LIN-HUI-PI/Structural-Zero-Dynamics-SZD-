"""Command-line interface for the frozen SZD v0.1 experiment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from . import __version__


FROZEN = {
    "g_min": 2,
    "band": [0.5, 1.5],
    "eta_max": 0.2,
    "seeds": {"calibration": 721049, "test": 3862407, "bootstrap": 930851},
}


def _run_module(module: str, output: Path, workers: int, *args: str) -> int:
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["SZD_OUTPUT_DIR"] = str(output.resolve())
    env["SZD_WORKERS"] = str(workers)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    command = [sys.executable, "-m", module, *args]
    return subprocess.call(command, env=env)


def quickcheck() -> None:
    """Run small deterministic checks without generating the full dataset."""
    import numpy as np

    from .reference import ALPHA, Flow, classify, features

    initial = np.array([-0.5, 0.5])
    flow = Flow(initial, ALPHA)
    collision = 0.25
    offsets = np.array([0.1, 0.04, 0.01])
    for offset in offsets:
        roots = flow.roots(collision - offset)
        gap = abs(roots[0] - roots[1])
        expected = np.sqrt(8 * ALPHA * offset)
        if not np.isclose(gap, expected, rtol=1e-10, atol=1e-12):
            raise AssertionError((gap, expected))

    now = flow.roots(0.20)
    previous = flow.roots(0.16)
    feature = features(now, previous, 1e-3)
    decisions = classify(feature, [(2, (0.5, 1.5), np.inf, False)], len(now))
    if len(decisions) != 1:
        raise AssertionError(decisions)

    print(json.dumps({
        "status": "ok",
        "quadratic_square_root_law": True,
        "detector_pipeline": True,
        "version": __version__,
    }, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="szd", description="Structural Zero Dynamics v0.1 reproducibility tool"
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("info", help="print frozen thresholds and random seeds")
    commands.add_parser("quickcheck", help="run fast mathematical and detector checks")

    run = commands.add_parser("run", help="run a frozen experiment phase")
    run.add_argument("phase", choices=("calibration", "test"))
    run.add_argument("--output", type=Path, default=Path("szd-output"))
    run.add_argument("--workers", type=int, default=6)

    verify = commands.add_parser("verify", help="audit generated calibration and test files")
    verify.add_argument("--output", type=Path, default=Path("szd-output"))
    verify.add_argument("--workers", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "info":
        print(json.dumps({"version": __version__, **FROZEN}, indent=2))
        return 0
    if args.command == "quickcheck":
        quickcheck()
        return 0
    if args.command == "run":
        if args.workers < 1:
            raise SystemExit("--workers must be at least 1")
        if args.phase == "test" and not (args.output / "frozen.json").exists():
            raise SystemExit("Run calibration first; frozen.json is missing.")
        return _run_module("szd.reference", args.output, args.workers, args.phase)
    if args.command == "verify":
        return _run_module("szd.verify", args.output, args.workers)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
