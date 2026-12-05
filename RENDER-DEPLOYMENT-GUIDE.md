# Deploy the Campus Vision AI update to your existing Render service

Your Render account already has a Free Web Service named `campus-vision-vehicletrace-api`, connected to `https://github.com/Nishanth6609/campus-vision-ai`, branch `main`, with root directory `Campus-Vision-AI-Merged`. Keep this existing service; do not create a second service.

## 1. Update the GitHub repository

1. Extract this ZIP on Windows.
2. Open the extracted `Campus-Vision-AI-Merged` folder.
3. Replace the contents of the `Campus-Vision-AI-Merged` folder in your GitHub repository with these updated files. Preserve the folder name because Render's existing Root Directory points to it.
4. Commit and push the changes to `main`.

## 2. Update the existing Render Web Service

Open https://dashboard.render.com/web/srv-dc7f8fmk1f9s73djunag and keep its Free plan and existing root directory. In **Settings → Build & Deploy**, set:

- Root Directory: `Campus-Vision-AI-Merged`
- Build Command: `pip install --no-cache-dir -r requirements-render.txt`
- Start Command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
- Health Check Path: `/api/health`

Save changes. The push to `main` or a manual deploy will start a deployment.

## 3. Add provider secrets

In **Environment**, add:

- `AI_PROVIDER` = `gemini`
- `GEMINI_MODEL` = `gemini-2.5-flash`
- `GEMINI_API_KEY` = your Google AI Studio key
- `OLLAMA_URL` = `https://ollama.com`
- `OLLAMA_MODEL` = `gemma4:31b` (change to a model available to your Ollama account)
- `OLLAMA_API_KEY` = your Ollama Cloud API key
- `AI_TIMEOUT_SECONDS` = `90`
- `MAX_UPLOAD_MB` = `25`
- `MAX_VIDEO_FRAMES` = `900`

Optional: set `API_ACCESS_TOKEN` to a long random secret. If you set it, enter the same value in VehicleTrace's API key field. Do not paste provider keys into frontend files or commit them to GitHub.

## 4. Verify

After the deploy succeeds, open `https://campus-vision-vehicletrace-api.onrender.com/` and check:

- `/api/health` — API responds
- `/api/ai/status` — provider configuration is reported without revealing secrets
- VehicleTrace — API address auto-fills to the current website origin

## Current scope and Free-plan limitations

The code currently supports uploaded video and browser-camera capture from the device viewing the website. Direct RTSP CCTV ingestion is not implemented; campus RTSP cameras require a secure gateway/network path and an additional ingestion feature.

Render Free services sleep after 15 minutes idle, use ephemeral filesystems and cannot attach persistent disks. SQLite history and generated videos are temporary. Free compute is also too constrained to promise reliable YOLO segmentation, ReID, or multiple live streams. Treat this as a cloud-connected prototype; reliable CCTV inference and durable history require stronger compute and persistent/object storage.
