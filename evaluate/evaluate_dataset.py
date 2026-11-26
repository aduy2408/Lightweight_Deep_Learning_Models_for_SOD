#!/usr/bin/env python3
"""Evaluate a YOLO checkpoint on one declared dataset split."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_ULTRALYTICS = ROOT / "models_related" / "ultralytics"
if str(LOCAL_ULTRALYTICS) not in sys.path:
    sys.path.insert(0, str(LOCAL_ULTRALYTICS))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--project", type=Path, default=Path("runs/evaluate"))
    parser.add_argument("--name", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    if not args.data.is_file():
        raise FileNotFoundError(args.data)

    from ultralytics import YOLO

    model = YOLO(str(args.weights), task="detect")
    name = args.name or f"{args.weights.stem}_{args.split}"
    metrics = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        conf=args.conf,
        iou=args.iou,
        project=str(args.project),
        name=name,
        plots=True,
        save_json=True,
    )
    values = {key: float(value) for key, value in metrics.results_dict.items()}
    values.update({
        "weights": str(args.weights),
        "data": str(args.data),
        "split": args.split,
        "image_size": args.imgsz,
        "batch_size": args.batch,
        "conf": args.conf,
        "nms_iou": args.iou,
    })
    output = Path(metrics.save_dir) / "evaluation_metrics.json"
    output.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(values, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
