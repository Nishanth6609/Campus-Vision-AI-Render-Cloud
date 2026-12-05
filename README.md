# Campus Vision AI — merged PoC

This bundle joins the Campus Vision graphics dashboard and VehicleTrace AI in one site.

## Website options

- Open `site/index.html` and choose Campus Operations or VehicleTrace AI.
- Both workspaces include an “All workspaces” link back to the chooser.
- Publish only the `site/` folder as a static site on Netlify.
- GitHub Pages deploys the `site/` folder on every push to `main`. The Campus Operations dashboard is available at `https://nishanth6609.github.io/Campus-Vision-AI-Render-Cloud/campus/`.
- VehicleTrace AI is available at `https://nishanth6609.github.io/Campus-Vision-AI-Render-Cloud/vehicletrace/`. The static page needs a separately running or hosted API for live inference, clip analysis, and saved searches.
- The Campus Operations dashboard uses simulated data until connected to a compatible backend.

## VehicleTrace live inference

The browser interface is static; YOLO instance-segmentation inference, ByteTrack, colour profiling, cross-camera appearance matching, and the Ollama/Gemini assistant run in the FastAPI service under `api/`. Install Python 3.11 and packages with `python -m pip install -r requirements.txt`, then run `uvicorn api.main:app --host 127.0.0.1 --port 8010` from this folder (or use `scripts/start-api.ps1`). Configure the API URL in VehicleTrace. For remote devices, host this API separately over HTTPS, set `CORS_ORIGINS` to the exact site origin, and set a private `API_ACCESS_TOKEN` in the host's secret settings. Enter that API URL and key in the page on each device. Netlify hosts only the static interface, not Python/PyTorch inference.

The Campus Operations dashboard is a simulation unless connected to a compatible WebSocket service. Do not present simulated values as live camera observations.

## Included source

- `site/` — Netlify-ready website pages and assets.
- `api/` — VehicleTrace Python API and tracker configuration.
- `requirements.txt`, `.env.example`, and `scripts/` — setup support.

No model weights, local database, environment secrets, or Python virtual environment are included.


## Segmentation-aware colour tracing

The default detector is `yolo11n-seg.pt`. Each detected vehicle instance mask is used to exclude much of the road/background before HSV/LAB paint estimation. Per-frame estimates are aggregated for each track. This improves robustness but is not a guarantee of exact paint colour: shadows, reflections, night lighting, camera white balance, partial occlusion and poor masks still affect results. Download model weights once while online; keep the `.pt` file locally for offline inference.

## Cross-camera Re-ID: trained OSNet option

The API uses Torchreid OSNet (`osnet_x1_0`) only when the optional dependency and a local vehicle-fine-tuned checkpoint are configured. Install PyTorch and torchvision for your platform, then run `python -m pip install -r requirements-reid.txt`. A VeRi-776 fine-tuning starter is included in `tools/train_vehicle_reid.py`; see `REID-MODEL-SETUP.md`. Set `REID_DEVICE=cpu` or `cuda` and `REID_WEIGHTS` to a local compatible checkpoint (required for trained mode). Check `/api/ai/status` or `/api/health` to confirm `trained: true`. If OSNet cannot load, the API explicitly reports that it is using the non-trained HSV+HOG fallback. Do not describe fallback results as trained Re-ID. For high-confidence vehicle-specific deployment, fine-tune OSNet on a vehicle Re-ID dataset such as VeRi-776/VehicleID and validate thresholds on the actual camera network.

Cross-camera matches remain candidate associations, not verified identities. They are not calibrated probabilities and require human review. The service does not infer driver identity or read licence plates.

## Ollama offline + Google AI Studio Gemini

The browser assistant calls the API; provider secrets stay on the API host. Copy `.env.example` to `.env`. For offline mode install Ollama, pull a model once (example: `ollama pull llama3.2:3b`), start Ollama, then set `AI_PROVIDER=ollama`, `OLLAMA_URL=http://127.0.0.1:11434`, and `OLLAMA_MODEL=llama3.2:3b`. Once the model is downloaded, assistant chat works without internet.

For cloud mode, create a Gemini API key in Google AI Studio and set `GEMINI_API_KEY` and `GEMINI_MODEL=gemini-2.5-flash`. Choose the provider in the VehicleTrace assistant panel or set `AI_PROVIDER=gemini`. Do not put the key in frontend JavaScript or commit `.env`. Gemini requires internet access.

`GET /api/ai/status` reports provider configuration without returning secrets. `POST /api/ai/chat` accepts `{ "provider": "ollama"|"gemini", "message": "..." }`.

## Offline preparation

While internet is available, install Python packages, download the YOLO segmentation weights, install/pull your Ollama model, and install/configure the optional OSNet checkpoint. Then disconnect internet and use local API + local Ollama. Gemini is unavailable offline.


## Render cloud deployment (single web service)

This deployment serves both the static dashboard and FastAPI from one Render Web Service and one HTTPS origin. The VehicleTrace API address defaults to the current website origin; no localhost URL is required.

1. Push this project folder to a GitHub repository.
2. In Render, choose **New → Blueprint**, connect that repository, and select the included `render.yaml`.
3. Keep the service on the Free plan for a prototype, select the Singapore region, and apply the Blueprint.
4. In the service's **Environment** page, set `GEMINI_API_KEY` and `OLLAMA_API_KEY` to your own provider keys. Optionally set `API_ACCESS_TOKEN` to a long random bearer token; if set, enter that same token in the VehicleTrace API key field in the browser. Never commit real keys.
5. Open the generated `https://...onrender.com` URL. The chooser, Campus Operations page, VehicleTrace page and API share that origin.

### Free-plan constraints (read before using real cameras)

Render Free web services sleep after 15 minutes without inbound traffic, have an ephemeral filesystem, cannot attach persistent disks, and have limited CPU/RAM. The SQLite sighting index and generated annotated clips are therefore temporary and can disappear on restart/redeploy/sleep. The included YOLO segmentation and OpenCV processing may be too memory/CPU intensive for the Free instance; use this deployment for dashboard/API wiring and small experiments, not dependable multi-camera inference or production CCTV. For durable history and reliable inference, upgrade compute and attach persistent storage or move the database/video artifacts to managed external storage.

### Camera input scope

The current source supports uploaded video files and browser-camera capture from the device viewing the page. It does **not** implement direct RTSP camera ingestion. RTSP requires an additional camera gateway/agent with secure network reachability to the campus cameras; a public Render URL alone cannot see cameras isolated on a campus LAN.

### AI providers

Gemini uses `GEMINI_API_KEY`. Ollama Cloud uses `OLLAMA_URL=https://ollama.com`, `OLLAMA_API_KEY`, and `OLLAMA_MODEL` through the hosted API; no Ollama daemon is deployed on Render. Both credentials are read only by the backend.
