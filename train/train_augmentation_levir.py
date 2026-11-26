#!/usr/bin/env python3
"""Train the LEVIR-Ship augmentation protocol with OACP and Mosaic disabled."""
from __future__ import annotations

import sys

from train_submission import main


DEFAULTS = [
    "--mode", "augmentation",
    "--model", "models_related/models_config/yolov8/levir/yolov8n_p2_levir_baseline.yaml",
    "--pretrained", "yolov8n.pt",
    "--imgsz", "512",
    "--batch", "8",
    "--mosaic", "0",
    "--close-mosaic", "0",
    "--context-augment", "oacp",
    "--copy-paste-enabled",
    "--project", "runs/augmentation/levir",
]


if __name__ == "__main__":
    main([*DEFAULTS, *sys.argv[1:]])
