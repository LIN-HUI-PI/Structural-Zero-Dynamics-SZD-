"""Command-line interface for SZD Detector v0.1."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .core import DetectorConfig, detect


def _root(value: Any) -> complex:
    if isinstance(value, (int, float)):
        return complex(value)
    if isinstance(value, list) and len(value) == 2:
        return complex(value[0], value[1])
    if isinstance(value, dict) and "re" in value:
        return complex(value["re"], value.get("im", 0))
    raise ValueError("each root must be a number, [real, imag], or {re, im}")


def evaluate_payload(payload: dict[str, Any], include_pairs: bool = False) -> dict[str, Any]:
    settings = payload.get("config", {})
    if "closing_band" in settings:
        settings = dict(settings)
        settings["closing_band"] = tuple(settings["closing_band"])
    config = DetectorConfig(variant=payload.get("variant", "D"), **settings)
    result = detect(
        [_root(value) for value in payload.get("current_roots", [])],
        [_root(value) for value in payload.get("previous_roots", [])],
        float(payload["sigma"]),
        config,
        include_pairs=include_pairs or bool(payload.get("include_pairs")),
    )
    return result.to_dict(include_pairs=include_pairs or bool(payload.get("include_pairs")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate one SZD root-snapshot window")
    parser.add_argument("input", nargs="?", help="JSON input file; stdin when omitted")
    parser.add_argument("--include-pairs", action="store_true", help="include diagnostics for every pair")
    parser.add_argument("--compact", action="store_true", help="emit compact JSON")
    args = parser.parse_args(argv)

    try:
        if args.input:
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        else:
            payload = json.load(sys.stdin)
        output = evaluate_payload(payload, include_pairs=args.include_pairs)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError) as exc:
        json.dump({"error": str(exc)}, sys.stderr, ensure_ascii=False)
        sys.stderr.write("\n")
        return 2

    json.dump(output, sys.stdout, ensure_ascii=False, indent=None if args.compact else 2, allow_nan=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

