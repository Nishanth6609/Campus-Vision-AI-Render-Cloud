# Upgrade notes — dual AI, segmented colour, cross-camera Re-ID

## Implemented in this source bundle
- YOLO segmentation model default (`yolo11n-seg.pt`) with instance-mask-filtered body paint colour analysis and per-track multi-frame aggregation.
- Cross-camera Re-ID adapter that loads a local Torchreid OSNet checkpoint when configured; explicit non-trained HSV+HOG fallback and runtime status reporting otherwise.
- VeRi-776 OSNet fine-tuning starter at `tools/train_vehicle_reid.py` and setup guide at `REID-MODEL-SETUP.md`.
- API endpoints `GET /api/ai/status` and `POST /api/ai/chat` for Ollama and Google AI Studio Gemini.
- VehicleTrace web assistant with provider selector and API-side secret handling.
- Environment templates and offline/cloud setup instructions.

## What is not bundled
- YOLO segmentation weights, Ollama model weights, Gemini API key, PyTorch/OSNet checkpoint, user videos, and database. These are deliberately not included in the ZIP. Download/configure them on the API host as documented.
- Trained OSNet is not active until a compatible vehicle-fine-tuned checkpoint is supplied in `REID_WEIGHTS`; the API will report the HSV+HOG fallback until then. The ZIP includes the training starter, not a trained checkpoint.

## Smoke checks performed
- Python syntax compilation passed for API, vehicle intelligence, and training starter.
- JavaScript syntax check passed.
- HTML/JavaScript assistant control IDs verified.
- Synthetic masked-red vehicle crop returned `red` from the segmentation-aware colour estimator.
- Full API startup/integration test was not run in this build environment because `ultralytics` is not installed here. Install `requirements.txt` before starting the API.
