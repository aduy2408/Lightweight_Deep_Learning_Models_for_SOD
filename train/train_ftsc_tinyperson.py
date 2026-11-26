#!/usr/bin/env python3
"""Train the report-selected TinyPerson Local-Contrast + FTSC configuration with MuSGD."""
from __future__ import annotations

import sys

from train_submission import main


DEFAULTS = [
    "--mode", "ftsc",
    "--model", "models_related/models_config/yolov8/tinyperson/yolov8n_p2_tinyperson_local_contrast_ftsc.yaml",
    "--pretrained", "yolov8n.pt",
    "--imgsz", "640",
    "--batch", "8",
    "--mosaic", "1",
    "--close-mosaic", "10",
    "--project", "runs/ftsc/tinyperson",
]


if __name__ == "__main__":
    main([*DEFAULTS, *sys.argv[1:]])
