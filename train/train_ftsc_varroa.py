#!/usr/bin/env python3
"""Train the report-selected Varroa YOLOv8n + FTSC + Edge Cue (P3) configuration with MuSGD."""
from __future__ import annotations

import sys

from train_submission import main


DEFAULTS = [
    "--mode", "ftsc",
    "--model", "models_related/models_config/yolov8/varroa/yolov8n_varroa_ftsc_edge_p3_detect_only.yaml",
    "--pretrained", "yolov8n.pt",
    "--imgsz", "640",
    "--batch", "8",
    "--mosaic", "1",
    "--close-mosaic", "10",
    "--project", "runs/ftsc/varroa",
]


if __name__ == "__main__":
    main([*DEFAULTS, *sys.argv[1:]])
