# Inference API and dashboard

This bundle contains the report-facing workstation FastAPI gateway, browser
dashboard, dataset router, automatic tiling, and Jetson proxy service.

Checkpoints, datasets, manifests, calibration data, exported engines,
credentials, and benchmark outputs stay external. The service imports the
canonical detector implementation from `models_related/ultralytics`.

The bundle also includes the SRM-aware custom Ultralytics runtime,
checkpoint-compatibility shim, export/evaluation helpers under `code/`, and
Jetson benchmark runners under `jetson/`. These tools use the same SRM modules
and YAMLs as the training submission.

Run the workstation gateway from the submission root:

```bash
python -m uvicorn --app-dir inference_bundle app:app --host 127.0.0.1 --port 8501
```

Jetson deployment is documented in `jetson_api/README.md`; it synchronizes
`models_related/ultralytics` into the Jetson service's `custom_code/ultralytics`.
