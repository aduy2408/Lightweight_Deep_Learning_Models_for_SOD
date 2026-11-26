#!/usr/bin/env python3
"""Convert Varroa source annotations into a seeded Ultralytics YOLO dataset."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

SPLITS = ("train", "val", "test")
GT_SOURCES = ("gt_one", "gt_filtered")
CLASS_POLICIES = ("all", "only-class-1", "drop-class-3", "map-3-to-1")


@dataclass(frozen=True)
class Sample:
    source_split: str
    image: str
    class_token: str
    boxes: tuple[tuple[float, float, float, float], ...]

    @property
    def positive(self) -> bool:
        return bool(self.boxes) and self.class_token != "0"


def resolve_root(root: str | Path) -> Path:
    path = Path(root).expanduser().resolve()
    missing = [split for split in SPLITS if not (path / split / "videos").is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing split/video folders under {path}: {', '.join(missing)}")
    return path


def parse_records(root: Path, gt_source: str) -> list[Sample]:
    records: list[Sample] = []
    for split in SPLITS:
        annotation = root / split / f"{gt_source}.csv"
        if not annotation.is_file():
            raise FileNotFoundError(annotation)
        for raw in annotation.read_text(encoding="utf-8").splitlines():
            fields = raw.split()
            if len(fields) < 2:
                continue
            values = [float(value) for value in fields[2:]]
            boxes = tuple(
                tuple(values[index : index + 4])
                for index in range(0, len(values) - 3, 4)
            )
            class_token = "1" if gt_source == "gt_filtered" and boxes else fields[1]
            records.append(Sample(split, fields[0], class_token, boxes))
    return records


def filter_records(records: list[Sample], *, only_positives: bool, class_policy: str) -> list[Sample]:
    result: list[Sample] = []
    seen: set[tuple[str, str]] = set()
    for record in records:
        if only_positives and not record.positive:
            continue
        if class_policy == "only-class-1" and record.class_token != "1":
            continue
        if class_policy == "drop-class-3" and record.class_token == "3":
            continue
        if (record.source_split, record.image) in seen:
            continue
        seen.add((record.source_split, record.image))
        result.append(record)
    return result


def split_records(records: list[Sample], seed: int) -> dict[str, list[Sample]]:
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    val_count = round(len(shuffled) * 0.15)
    test_count = round(len(shuffled) * 0.15)
    return {
        "train": shuffled[val_count + test_count :],
        "val": shuffled[:val_count],
        "test": shuffled[val_count : val_count + test_count],
    }


def xyxy_to_yolo(box: tuple[float, float, float, float], width: int, height: int) -> str | None:
    x1, y1, x2, y2 = box
    left, right = sorted((max(0.0, min(x1, width)), max(0.0, min(x2, width))))
    top, bottom = sorted((max(0.0, min(y1, height)), max(0.0, min(y2, height))))
    if right <= left or bottom <= top:
        return None
    return f"0 {(left + right) / (2 * width):.8f} {(top + bottom) / (2 * height):.8f} {(right - left) / width:.8f} {(bottom - top) / height:.8f}"


def prepare(
    root: str | Path,
    out_dir: str | Path,
    *,
    seed: int = 42,
    gt_source: str = "gt_one",
    only_positives: bool = True,
    class_policy: str = "map-3-to-1",
    limit: int = 0,
    copy_images: bool = True,
) -> Path:
    if gt_source not in GT_SOURCES:
        raise ValueError(f"Unsupported gt_source: {gt_source}")
    if class_policy not in CLASS_POLICIES:
        raise ValueError(f"Unsupported class_policy: {class_policy}")
    root_path = resolve_root(root)
    output = Path(out_dir).expanduser()
    if not output.is_absolute():
        output = (root_path / output).resolve()
    records = filter_records(
        parse_records(root_path, gt_source),
        only_positives=only_positives,
        class_policy=class_policy,
    )
    assigned = split_records(records, seed)
    counts: dict[str, int] = {}
    for split in SPLITS:
        selected = assigned[split][:limit] if limit else assigned[split]
        counts[split] = len(selected)
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        if image_dir.exists():
            shutil.rmtree(image_dir)
        if label_dir.exists():
            shutil.rmtree(label_dir)
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for index, record in enumerate(selected):
            source_image = root_path / record.source_split / record.image
            if not source_image.is_file():
                raise FileNotFoundError(source_image)
            name = f"{record.source_split}__{Path(record.image).as_posix().replace('/', '__')}"
            destination = image_dir / name
            if copy_images:
                shutil.copy2(source_image, destination)
            with Image.open(source_image) as image:
                rows = [
                    row
                    for box in record.boxes
                    if (row := xyxy_to_yolo(box, image.width, image.height)) is not None
                ]
            (label_dir / f"{Path(name).stem}.txt").write_text("\n".join(rows), encoding="utf-8")

    output.mkdir(parents=True, exist_ok=True)
    (output / "split_manifest.json").write_text(
        json.dumps({"seed": seed, "counts": counts, "gt_source": gt_source, "class_policy": class_policy}, indent=2) + "\n",
        encoding="utf-8",
    )
    yaml_path = output / "varroa.yaml"
    yaml_path.write_text(
        f"path: {output}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames: [varroa]\nsplit_counts: {counts}\ngt_source: {gt_source}\nonly_positives: {str(only_positives).lower()}\nclass_policy: {class_policy}\nseed: {seed}\n",
        encoding="utf-8",
    )
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Varroa root containing train/val/test/videos and gt CSV files")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gt-source", choices=GT_SOURCES, default="gt_one")
    parser.add_argument("--class-policy", choices=CLASS_POLICIES, default="map-3-to-1")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-only-positives", action="store_true")
    parser.add_argument("--no-copy-images", action="store_true")
    args = parser.parse_args()
    print(prepare(args.root, args.out_dir, seed=args.seed, gt_source=args.gt_source, class_policy=args.class_policy, limit=args.limit, only_positives=not args.no_only_positives, copy_images=not args.no_copy_images))


if __name__ == "__main__":
    main()
