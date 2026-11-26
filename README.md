# Capstone submission

This tree combines the capstone training/augmentation entry points with the FTSC implementation from `TLMHoang-AI/YOLO_FTSC`.

## Environment and dependencies

The training and general-purpose dependency file is `requirements.txt`. It works
with a normal Python virtual environment, Conda, or an existing environment
such as `ml2`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install a matching PyTorch/torchvision pair for the target CUDA or CPU platform
before installing this file. The `ml2` environment is optional; it is only an
example of an environment that already provides that pair. The vendored
Ultralytics code is loaded from `models_related/ultralytics`; do not install
another pip `ultralytics` package over it.

Docker uses its own pinned file, `inference_bundle/requirements.txt`, so the
image build remains reproducible and independent of the host environment.


## Training

Generic entry points:

```bash
python train/train_baseline.py --data /path/to/data.yaml
python train/train_augmentation.py --data /path/to/data.yaml --copy-paste 0.5 --mosaic 1
python train/train_ftsc_musgd.py \
  --model models_related/models_config/yolov8/levir/yolov8n_p2_levir_ftsc_nomosaic_h2_p2_p3.yaml \
  --pretrained yolov8n.pt --data /path/to/data.yaml
```

Dataset-specific baseline, augmentation, and FTSC entry points:

```bash
python train/train_baseline_levir.py --data /path/to/levir.yaml
python train/train_baseline_varroa.py --data /path/to/varroa.yaml
python train/train_baseline_tinyperson.py --data /path/to/tinyperson.yaml
python train/train_augmentation_levir.py --data /path/to/levir.yaml
python train/train_augmentation_varroa.py --data /path/to/varroa.yaml
python train/train_augmentation_tinyperson.py --data /path/to/tinyperson.yaml
python train/train_feature_enhancement_levir.py --data /path/to/levir.yaml
python train/train_ftsc_varroa.py --data /path/to/varroa.yaml
python train/train_ftsc_tinyperson.py --data /path/to/tinyperson.yaml
```

The dataset wrappers select the report resolution, batch size, Mosaic policy,
and `optimizer=MuSGD` (`lr0=0.01`, `momentum=0.937`, `patience=20`).
Augmentation wrappers additionally expose OACP and project Copy-Paste modes.

Prepare the Varroa YOLO split and YAML directly from the source dataset:

```bash
python misc/prepare_varroa.py \
  --root /path/to/varroa \
  --out-dir /path/to/varroa_yolo \
  --seed 42
```

The preparer expects `train/`, `val/`, and `test/` folders containing
`videos/` plus `gt_one.csv` (or `gt_filtered.csv`). It writes
`varroa.yaml`, `split_manifest.json`, and the three YOLO image/label splits.

The TinyPerson split remains an external prepared YAML because its
corner-window merge protocol is handled by
`utils/prepare_tinyperson_merged_eval.py`.

The TinyPerson FTSC wrapper now uses the report-selected Local-Contrast Input
configuration. The feature cue is implemented in
`models_related/ultralytics/ultralytics/nn/modules/explicit_cues.py`.

Report-aligned SRM/ASRM entry points are available for LEVIR-Ship:

```bash
python train/train_srm_levir.py --data /path/to/levir.yaml
python train/train_srm_semantic_levir.py --data /path/to/levir.yaml
python train/train_asrm_context_levir.py --data /path/to/levir.yaml
```

Their canonical YAMLs and SRM modules are under
`models_related/models_config/yolov8/srm/` and
`models_related/ultralytics/ultralytics/nn/modules/`.

The production-facing API, dashboard UI, router, Jetson service, SRM-aware
runtime, export helpers, and benchmark/evaluation scripts are under
`inference_bundle/`; checkpoints and datasets remain external.

## Evaluation

Generic validation/test evaluation:

```bash
python evaluate/evaluate_dataset.py \
  --weights runs/ftsc/levir/ftsc_levir_seed42/weights/best.pt \
  --data /path/to/data.yaml --split test --imgsz 512 --batch 8 --iou 0.5
```

The dataset-specific evaluators emit the report's three accuracy metrics:
`AP50`, `mAP50-95`, and `AP50_small`; `AP75` is also recorded. For the
TinyPerson corner-window protocol, use its dedicated entrypoint:

```bash
python evaluate/evaluate_tinyperson.py \
  --model /path/to/best.pt --data-root /path/to/datasets \
  --results-root runs/evaluate/tinyperson --iou 0.5
```


## Tiled video inference

```bash
python inference/tiled_video.py --weights runs/submission/ftsc_musgd_seed42/weights/best.pt \
  --source input.mp4 --output output_tiled.mp4 --tile-size 1024 --overlap 0.2
```

The script runs the same model on overlapping tiles, maps detections back to full-frame coordinates, applies class-aware NMS, and writes an annotated video.
