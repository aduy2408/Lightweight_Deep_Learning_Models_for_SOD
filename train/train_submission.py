#!/usr/bin/env python3
"""Run baseline, augmentation, or FTSC training with the canonical MuSGD recipe."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
LOCAL_ULTRALYTICS = ROOT / "models_related" / "ultralytics"
for path in (ROOT, LOCAL_ULTRALYTICS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("baseline", "augmentation", "ftsc"), default="baseline")
    p.add_argument("--data", required=True, help="Ultralytics dataset YAML")
    p.add_argument("--model", default="yolov8n.pt", help="weights or model YAML")
    p.add_argument("--pretrained", default=None, help="optional checkpoint for a model YAML")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--project", default="runs/submission")
    p.add_argument("--name", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--copy-paste", type=float, default=0.0)
    p.add_argument("--copy-paste-enabled", action="store_true")
    p.add_argument("--copy-paste-mode", choices=("flip", "mixup", "single", "negative_canvas"), default="single")
    p.add_argument("--mosaic", type=float, default=0.0)
    p.add_argument("--mosaic-policy", choices=("standard", "hard_negative"), default="standard")
    p.add_argument("--context-augment", choices=("none", "oacp"), default="none")
    p.add_argument("--close-mosaic", type=int, default=0)
    return p.parse_args(argv)


def load_pretrained(model, pretrained: str, case: str) -> dict[str, int]:
    """Transfer stock weights across input-tap layers inserted by SRM YAMLs."""
    from ultralytics.utils.torch_utils import intersect_dicts
    from ultralytics import YOLO

    source = YOLO(pretrained)
    source_state = source.model.float().state_dict()
    target_state = model.model.state_dict()
    matched = intersect_dicts(source_state, target_state, smart_transfer=True)
    model.load(pretrained, smart_transfer=True)
    remapped = {}
    input_conv_adapted = 0
    first = model.model.model[0].__class__.__name__
    if first in {"Identity", "RGBToHSV", "RGBColorAugment"}:
        offset = 0
        for layer in model.model.model:
            if layer.__class__.__name__ in {"Identity", "RGBToHSV", "RGBColorAugment", "RGBExplicitCue"}:
                offset += 1
            else:
                break
        for source_key, value in source_state.items():
            parts = source_key.split(".")
            if len(parts) < 3 or parts[0] != "model" or not parts[1].isdigit():
                continue
            layer_index = int(parts[1])
            if not 0 <= layer_index <= 9:
                continue
            parts[1] = str(layer_index + offset)
            target_key = ".".join(parts)
            if target_key not in target_state:
                continue
            if target_state[target_key].shape == value.shape:
                remapped[target_key] = value
            elif (
                target_key == f"model.{offset}.conv.weight"
                and value.ndim == 4
                and value.shape[0] == target_state[target_key].shape[0]
                and value.shape[1] == 3
                and value.shape[2:] == target_state[target_key].shape[2:]
                and target_state[target_key].shape[1] > 3
            ):
                expanded = target_state[target_key].clone()
                expanded[:, :3] = value
                expanded[:, 3:] = value.mean(dim=1, keepdim=True).expand_as(expanded[:, 3:])
                remapped[target_key] = expanded
                input_conv_adapted += 1
        model.model.load_state_dict(remapped, strict=False)
        if not remapped:
            raise RuntimeError(f"{case}: shifted backbone received no pretrained remap tensors")
    report = {
        "total": len(matched) + len(remapped),
        "direct": len(matched),
        "backbone_remapped": len(remapped),
        "input_conv_adapted": input_conv_adapted,
    }
    print(f"Pretrained transfer from {pretrained} (case={case}): {report}")
    return report


def main(argv: list[str] | None = None) -> None:
    from ultralytics import YOLO

    args = parse_args(argv)
    if args.context_augment == "oacp":
        os.environ["YOLO_CONTEXT_AUG"] = "oacp"
    else:
        os.environ.pop("YOLO_CONTEXT_AUG", None)
    model = YOLO(args.model)
    if args.pretrained:
        load_pretrained(model, args.pretrained, str(args.model))
    name = args.name or f"{args.mode}_musgd_seed{args.seed}"
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=name,
        seed=args.seed,
        deterministic=True,
        optimizer="MuSGD",
        lr0=0.01,
        momentum=0.937,
        cos_lr=False,
        patience=20,
        lrf=0.01,
        copy_paste=args.copy_paste if args.mode == "augmentation" else 0.0,
        copy_paste_p=args.copy_paste if args.mode == "augmentation" else 0.0,
        copy_paste_enabled=args.copy_paste_enabled if args.mode == "augmentation" else False,
        copy_paste_mode=args.copy_paste_mode if args.mode == "augmentation" else "single",
        mosaic=args.mosaic,
        mosaic_policy=args.mosaic_policy,
        close_mosaic=args.close_mosaic,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
