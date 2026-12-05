# VehicleTrace AI · User Guide

VehicleTrace AI is a hackathon PoC for locating a vehicle in campus CCTV when its license plate is unreadable. It analyzes vehicle appearance, camera/zone, and time, then shows the track and supporting crop for a person to review.

## Start the PoC

1. Install Python 3.11 and follow the setup commands in `README.md`.
2. Start the API with `uvicorn api.main:app --host 127.0.0.1 --port 8010` (or run `powershell -ExecutionPolicy Bypass -File .\scripts\start-api.ps1`).
3. Run `./scripts/prepare-netlify.ps1`, then serve the interface with `python -m http.server 5500 --directory netlify-site`.
4. Open `http://localhost:5500`. The API status at the top should say **Inference API connected**.

Install Python packages first with `python -m pip install -r requirements.txt`. The first analysis downloads the YOLO segmentation model weights (`yolo11n-seg.pt` by default). Keep the weights cached for offline use. Keep the API window open while using the web page.

## Live camera

1. Enter a camera or zone label such as **North Gate**.
2. Choose **Start live camera** and allow browser camera access.
3. Vehicle boxes appear over the preview. Track cards list the temporary ID, class, colour estimate, first and last seen time, frame count, and evidence crop.
4. Choose **Stop** to turn off the camera and close the tracking session.

The page sends resized camera frames to the API only while the live session is running. The API keeps one live session at a time. On the GitHub Pages or Netlify-hosted page, set the API address to a separately hosted HTTPS API; these services host only the static web interface. A phone's `127.0.0.1` is the phone itself, not the computer running the API.

## Stored clip

Enter the camera/zone label. If you know it, set the clip's start time so results show wall-clock times; otherwise the results show clip-relative time. Select a short supported video and choose **Analyze clip**. The result includes a playable annotated MP4 and a track card for each vehicle. Raw uploads are deleted after processing.

Supported types: MP4, MOV, AVI, MKV, WEBM, and M4V. The form sends the selected file to `POST /api/analyze`. The API returns clip-local track IDs, type, approximate colour, first/last seen time, number of frames, confidence, and evidence crops. Choose **Search sightings** below to filter the saved results by vehicle type, colour, camera/zone, or time. The API database must remain available for saved searches.

## Search

Choose a vehicle class or approximate colour, optionally add a camera label, and set **After (seconds in clip)** to narrow the time. Choose **Search sightings**. Results include the saved evidence crop and time information. Search data is stored in SQLite on the API machine, so the same API must be running for later searches.

## What the result means

- YOLO detects COCO vehicle classes: car, motorcycle, bus, and truck.
- ByteTrack links detections between frames inside one video or live session.
- Colour profiling uses the YOLO instance segmentation mask to reduce background pixels, then applies HSV/LAB paint-family estimation and multi-frame vote aggregation. It reports a heuristic confidence, not a calibrated probability. Lighting, shadows, glare, reflections, occlusion, crop size, and camera white balance can change the result.
- Cross-camera appearance descriptors use trained Torchreid OSNet when installed/configured; otherwise the API explicitly falls back to a handcrafted HSV+HOG descriptor. Check `/api/ai/status` to confirm the active engine. The `/api/reid/matches` endpoint compares tracks from different uploaded jobs and differently named cameras, returning ranked candidate pairs.
- Cross-camera results are experimental candidates, not verified identities. Similar models, viewpoint changes, poor crops, and lighting differences can cause false matches. Require human review; do not use for enforcement or consequential decisions.
- Track IDs reset between clips and sessions. The cross-camera endpoint does not silently merge IDs or claim a persistent identity.
- The PoC does not read plates, identify people, or make enforcement decisions.

## Stored data

The API stores vehicle metadata and evidence crops in `api/vehicletrace.db`. Annotated output clips use the operating system's temporary folder; old output is removed during a later clip analysis. For remote hosting, set `CORS_ORIGINS` to the exact site origin and set a long random `API_ACCESS_TOKEN` in the host's secret settings; enter that same key in the page on each device. The optional key is not committed to source. Do not connect unapproved camera feeds.

## Configure the two AI assistants

Copy `.env.example` to `.env` in the project root. For offline chat, install Ollama, run `ollama pull llama3.2:3b`, and leave `AI_PROVIDER=ollama`. For Google AI Studio, set `GEMINI_API_KEY` and `GEMINI_MODEL=gemini-2.5-flash`; select Gemini in the assistant panel. The API keeps the key server-side. Gemini requires internet.

The assistant provider switch only affects chat. Detection, segmentation, tracking, and Re-ID are local API operations. For a completely offline setup, download YOLO and OSNet weights and the Ollama model before disconnecting from the internet.

## Enable trained OSNet Re-ID

Install a PyTorch/torchvision build appropriate to your computer, then `python -m pip install -r requirements-reid.txt`. Set `REID_DEVICE=cpu` or `cuda`. Train or obtain a vehicle-fine-tuned OSNet checkpoint (a VeRi-776 starter script is included in `tools/train_vehicle_reid.py`), then set `REID_WEIGHTS` to its local path. Verify `/api/ai/status` reports `trained: true`; otherwise the clearly labelled HSV+HOG fallback is active. Cross-camera outputs are candidate matches and always need human review.
