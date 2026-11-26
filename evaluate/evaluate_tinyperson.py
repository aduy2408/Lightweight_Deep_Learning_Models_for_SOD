#!/usr/bin/env python3
"""Run the report's TinyPerson corner-window evaluation protocol."""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = ROOT / "evaluate" / "jetson" / "evaluate_ultralytics_tinyperson.py"
DEFAULT_EVALUATOR = ROOT / "vendor" / "tinyperson_cocoeval.py"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, default=DEFAULT_EVALUATOR)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--save-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    forwarded = [
        "--model", str(args.model),
        "--data-root", str(args.data_root),
        "--results-root", str(args.results_root),
        "--evaluator", str(args.evaluator),
        "--device", args.device,
        "--precision", args.precision,
        "--conf", str(args.conf),
        "--iou", str(args.iou),
        "--max-det", str(args.max_det),
    ]
    if args.predictions:
        forwarded.extend(("--predictions", str(args.predictions)))
    if args.save_only:
        forwarded.append("--save-only")
    old_argv = sys.argv
    try:
        sys.argv = [str(IMPLEMENTATION), *forwarded]
        runpy.run_path(str(IMPLEMENTATION), run_name="__main__")
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
