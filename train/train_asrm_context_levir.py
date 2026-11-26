#!/usr/bin/env python3
"""Train the report-aligned RGB+saturation ASRM context-refinement model."""
from __future__ import annotations

import sys

from train_submission import main


DEFAULTS = [
    "--mode", "baseline",
    "--model", "models_related/models_config/yolov8/srm/yolov8_baseline_gap_factorized_k15_rgb_saturation_asrm_k4k12k16_context_refine.yaml",
    "--pretrained", "yolov8n.pt",
    "--imgsz", "512",
    "--batch", "8",
    "--mosaic", "0",
    "--close-mosaic", "0",
    "--project", "runs/feature_enhancement/asrm_context/levir",
]


if __name__ == "__main__":
    main([*DEFAULTS, *sys.argv[1:]])
