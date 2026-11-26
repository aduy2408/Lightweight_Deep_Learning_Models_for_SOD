#!/usr/bin/env python3
"""Train the Varroa augmentation protocol with OACP and Mosaic enabled."""
from __future__ import annotations

import sys

from train_submission import main


DEFAULTS = [
    "--mode", "augmentation",
    "--model", "models_related/models_config/yolov8/varroa/yolov8n_varroa_ftsc_v0_p2p3_noftsc.yaml",
    "--pretrained", "yolov8n.pt",
    "--imgsz", "640",
    "--batch", "8",
    "--mosaic", "1",
    "--close-mosaic", "10",
    "--context-augment", "oacp",
    "--copy-paste", "0.5",
    "--copy-paste-enabled",
    "--project", "runs/augmentation/varroa",
]


if __name__ == "__main__":
    main([*DEFAULTS, *sys.argv[1:]])
