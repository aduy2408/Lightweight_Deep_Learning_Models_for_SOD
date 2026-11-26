#!/usr/bin/env python3
"""Train the report's LEVIR-Ship FTSC configuration with MuSGD."""
from __future__ import annotations

import sys

from train_submission import main


DEFAULTS = [
    "--mode", "ftsc",
    "--model", "models_related/models_config/yolov8/levir/yolov8n_p2_levir_ftsc_nomosaic_h2_p2_p3.yaml",
    "--pretrained", "yolov8n.pt",
    "--imgsz", "512",
    "--batch", "8",
    "--mosaic", "0",
    "--close-mosaic", "0",
    "--project", "runs/ftsc/levir",
]


if __name__ == "__main__":
    main([*DEFAULTS, *sys.argv[1:]])
