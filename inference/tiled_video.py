#!/usr/bin/env python3
"""Run YOLO inference on overlapping video tiles and merge detections."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tile-size", type=int, default=1024)
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--device", default=None)
    return p.parse_args()


def starts(length: int, tile: int, overlap: float) -> list[int]:
    step = max(1, int(tile * (1.0 - overlap)))
    values = list(range(0, max(length - tile, 0) + 1, step))
    if not values or values[-1] != max(length - tile, 0):
        values.append(max(length - tile, 0))
    return sorted(set(values))


def main() -> None:
    from ultralytics import YOLO

    args = parse_args()
    if not 0 <= args.overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise FileNotFoundError(args.source)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise OSError(f"cannot open output video: {args.output}")
    model = YOLO(args.weights)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            boxes, scores, classes = [], [], []
            for top in starts(height, args.tile_size, args.overlap):
                for left in starts(width, args.tile_size, args.overlap):
                    tile = frame[top : top + args.tile_size, left : left + args.tile_size]
                    result = model.predict(tile, conf=args.conf, iou=args.iou, device=args.device, verbose=False)[0]
                    if result.boxes is None or len(result.boxes) == 0:
                        continue
                    xyxy = result.boxes.xyxy.cpu().numpy()
                    boxes.append(xyxy + np.array([left, top, left, top], dtype=np.float32))
                    scores.append(result.boxes.conf.cpu().numpy())
                    classes.append(result.boxes.cls.cpu().numpy())
            if boxes:
                boxes = np.concatenate(boxes)
                scores = np.concatenate(scores)
                classes = np.concatenate(classes).astype(np.int64)
                keep = []
                for cls in np.unique(classes):
                    ids = np.flatnonzero(classes == cls)
                    selected = cv2.dnn.NMSBoxes(boxes[ids].tolist(), scores[ids].tolist(), args.conf, args.iou)
                    keep.extend(ids[np.asarray(selected).reshape(-1)].tolist() if len(selected) else [])
                for index in keep:
                    x1, y1, x2, y2 = boxes[index].astype(int)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{classes[index]}:{scores[index]:.2f}", (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            writer.write(frame)
    finally:
        cap.release()
        writer.release()


if __name__ == "__main__":
    main()
