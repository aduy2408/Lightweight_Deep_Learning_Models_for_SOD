#!/usr/bin/env python3
"""Train the YOLOv8n TinyPerson baseline with the common MuSGD recipe."""
from __future__ import annotations

import sys

from train_submission import main


DEFAULTS = [
    "--mode", "baseline",
    "--model", "models_related/models_config/yolov8/tinyperson/yolov8n_p2_tinyperson_h2_noftsc_nomosaic.yaml",
    "--pretrained", "yolov8n.pt",
    "--imgsz", "640",
    "--batch", "8",
    "--mosaic", "1",
    "--close-mosaic", "10",
    "--project", "runs/baseline/tinyperson",
]


if __name__ == "__main__":
    main([*DEFAULTS, *sys.argv[1:]])
