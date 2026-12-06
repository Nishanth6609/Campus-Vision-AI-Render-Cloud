"""Local VehicleTrace API for the campus vehicle-tracking proof of concept."""

from __future__ import annotations

import base64
import hmac
import os

# Keep native numerical libraries from creating large CPU thread pools on
# memory-constrained cloud instances. Set these before importing NumPy/OpenCV
# or PyTorch/Ultralytics.
for _thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_env, "1")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import sqlite3
import threading
import tempfile
import time
import uuid
import json
import urllib.request
import urllib.error
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, TYPE_CHECKING

import cv2
cv2.setNumThreads(1)
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from api.vehicle_intelligence import colour_profile, appearance_descriptor, cosine_similarity, segmentation_mask, reid_engine_status

if TYPE_CHECKING:
    from ultralytics import YOLO

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR.parent / ".env")
MODEL_NAME = os.getenv("YOLO_MODEL", "yolo11n-seg.pt")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "200")) * 1024 * 1024
MAX_FRAMES = int(os.getenv("MAX_VIDEO_FRAMES", "5400"))
# Analyze alternate source frames by default to reduce clip latency while retaining the original output FPS.
ANALYSIS_FRAME_STRIDE = max(1, min(4, int(os.getenv("ANALYSIS_FRAME_STRIDE", "2"))))
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
VEHICLE_CLASSES = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck
DATABASE_PATH = Path(os.getenv("VEHICLETRACE_DB", str(APP_DIR / "vehicletrace.db")))
OUTPUT_DIR = Path(tempfile.gettempdir()) / "vehicletrace-outputs"
SITE_DIR = APP_DIR.parent / "site"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VehicleTrace AI API", version="0.3.0")
origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.middleware("http")
async def optional_api_key(request, call_next):
    """Require a shared bearer key when API_ACCESS_TOKEN is configured."""
    expected = os.getenv("API_ACCESS_TOKEN", "").strip()
    if expected and request.method != "OPTIONS" and request.url.path != "/api/health":
        supplied = request.headers.get("authorization", "")
        if not hmac.compare_digest(supplied, f"Bearer {expected}"):
            return JSONResponse({"detail": "A valid API key is required."}, status_code=401)
    return await call_next(request)

model: YOLO | None = None
model_lock = threading.Lock()
live_sessions: dict[str, dict[str, Any]] = {}
live_sessions_lock = threading.Lock()
inference_lock = threading.Lock()


def load_yolo_model() -> YOLO:
    # Configure PyTorch before importing Ultralytics so its CPU runtime starts
    # with bounded thread pools. Model weights and inference settings are unchanged.
    import torch
    torch.set_num_threads(max(1, int(os.getenv("TORCH_NUM_THREADS", "1"))))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # PyTorch inter-op threads were already initialized.

    from ultralytics import YOLO
    return YOLO(MODEL_NAME)


def db_connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    with db_connect() as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS vehicle_tracks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                vehicle_type TEXT NOT NULL,
                colour TEXT NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                first_seconds REAL NOT NULL,
                last_seconds REAL NOT NULL,
                frames_seen INTEGER NOT NULL,
                average_confidence REAL NOT NULL,
                best_crop BLOB,
                created_at TEXT NOT NULL,
                UNIQUE(job_id, track_id)
            )"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_vehicle_tracks_search "
            "ON vehicle_tracks(vehicle_type, colour, camera_id, last_seen)"
        )
        # Backward-compatible schema upgrades for existing local PoC databases.
        existing = {row[1] for row in connection.execute("PRAGMA table_info(vehicle_tracks)").fetchall()}
        migrations = {
            "secondary_colour": "TEXT NOT NULL DEFAULT 'unknown'",
            "colour_confidence": "REAL NOT NULL DEFAULT 0",
            "colour_detail": "TEXT NOT NULL DEFAULT ''",
            "appearance_feature": "BLOB",
            "global_vehicle_id": "TEXT",
            "reid_score": "REAL",
            "reid_status": "TEXT NOT NULL DEFAULT 'unmatched'",
        }
        for column, declaration in migrations.items():
            if column not in existing:
                connection.execute(f"ALTER TABLE vehicle_tracks ADD COLUMN {column} {declaration}")


initialize_database()


def get_model() -> YOLO:
    global model
    # A first-request race can otherwise construct multiple PyTorch/YOLO
    # instances at once and exceed the Free instance's memory limit.
    if model is None:
        with model_lock:
            if model is None:
                model = load_yolo_model()
    return model


def parse_clip_start(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Clip start time must be a valid date and time.") from exc


def display_time(seconds: float, clip_start: datetime | None) -> str:
    if clip_start is not None:
        return (clip_start + timedelta(seconds=seconds)).isoformat(timespec="seconds")
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{secs:02}"


def estimate_colour(crop: Any) -> str:
    """Compatibility wrapper around the richer paint-colour estimator."""
    return colour_profile(crop)["colour"]


def update_track_colour(record: dict[str, Any], crop: Any, mask: Any = None) -> None:
    """Aggregate paint estimates across frames instead of trusting one crop."""
    profile = colour_profile(crop, mask)
    colour = profile["colour"]
    if colour == "unknown":
        return
    votes = record.setdefault("colour_votes", {})
    vote = votes.setdefault(colour, {"weight": 0.0, "count": 0, "confidence_sum": 0.0})
    confidence = float(profile["colour_confidence"])
    vote["weight"] += max(0.1, confidence)
    vote["count"] += 1
    vote["confidence_sum"] += confidence
    winner = max(votes.items(), key=lambda item: item[1]["weight"])[0]
    winning = votes[winner]
    total_weight = sum(item["weight"] for item in votes.values())
    consensus = winning["weight"] / max(1e-6, total_weight)
    usable_votes = sum(item["count"] for item in votes.values())
    mean_frame_confidence = winning["confidence_sum"] / max(1, winning["count"])
    # Do not publish a paint label from one lucky or misleading frame. Require
    # repeated usable observations and a clear temporal majority.
    if usable_votes < 3 or consensus < 0.60:
        record["colour"] = "unknown"
        record["secondary_colour"] = "unknown"
        record["colour_confidence"] = 0.0
        record["colour_detail"] = (
            f"Awaiting reliable colour consensus: {usable_votes} usable samples; "
            f"leading colour share {consensus:.0%}"
        )
        return
    # Penalise disagreement between sampled frames so a few misleading views do
    # not produce an apparently certain result for the whole track.
    record["colour"] = winner
    record["colour_confidence"] = round(mean_frame_confidence * consensus, 3)
    record["colour_detail"] = (
        f"Aggregated {sum(v['count'] for v in votes.values())} usable frame crops; "
        f"{winner} won {consensus:.0%} of weighted frame votes"
    )
    # Keep a secondary label only when it has meaningful independent support.
    alternatives = [(name, data) for name, data in votes.items() if name != winner]
    alternatives.sort(key=lambda item: item[1]["weight"], reverse=True)
    record["secondary_colour"] = (
        alternatives[0][0]
        if alternatives and alternatives[0][1]["weight"] >= winning["weight"] * 0.30
        else "unknown"
    )


def encode_crop(crop: Any) -> bytes | None:
    if crop is None or crop.size == 0:
        return None
    height, width = crop.shape[:2]
    scale = min(1.0, 480 / max(width, height))
    if scale < 1:
        crop = cv2.resize(crop, (max(1, int(width * scale)), max(1, int(height * scale))))
    ok, encoded = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return encoded.tobytes() if ok else None


def crop_data_url(value: bytes | None) -> str | None:
    if not value:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(value).decode("ascii")


def cleanup_old_outputs() -> None:
    cutoff = datetime.now().timestamp() - 6 * 60 * 60
    for output in OUTPUT_DIR.glob("*.mp4"):
        try:
            if output.stat().st_mtime < cutoff:
                output.unlink(missing_ok=True)
        except OSError:
            continue


def serialize_track(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    crop = item.pop("best_crop", None)
    item.pop("appearance_feature", None)  # Binary descriptor is only used by the Re-ID matcher.
    item["evidence_crop"] = crop_data_url(crop)
    item["average_confidence"] = round(float(item["average_confidence"]), 3)
    return item


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ready",
        "project": "VehicleTrace AI",
        "model": MODEL_NAME,
        "tracker": "ByteTrack",
        "colour_engine": "YOLO instance-segmentation-masked HSV/LAB multi-frame paint profile",
        "segmentation_model": MODEL_NAME,
        "cross_camera_reid": reid_engine_status(),
        "colour_confidence_note": "Heuristic confidence score, not a calibrated probability",
        "vehicle_classes": ["car", "motorcycle", "bus", "truck"],
        "model_loaded": model is not None or bool(live_sessions),
    }


@app.post("/api/live/sessions")
def create_live_session(camera_id: str = Form("Browser camera")) -> dict[str, Any]:
    """Start one browser-camera tracking session with an isolated ByteTrack state."""
    camera_id = camera_id.strip()[:80] or "Browser camera"
    with live_sessions_lock:
        if live_sessions:
            raise HTTPException(status_code=409, detail="A live camera session is already running on this API. Stop it before starting another.")
        session_id = str(uuid.uuid4())
        try:
            # Reuse the process-wide model instead of loading a second YOLO
            # copy for live camera mode. This is important on Render Free's
            # 512 MiB memory limit and keeps the same segmentation weights.
            with inference_lock:
                session_model = get_model()
                if session_model.predictor is not None:
                    session_model.predictor.trackers = None
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Could not load the YOLO model: {exc}") from exc
        started_at = datetime.now().astimezone()
        live_sessions[session_id] = {
            "model": session_model,
            "camera_id": camera_id,
            "started_at": started_at,
            "started_monotonic": time.monotonic(),
            "tracks": {},
            "lock": threading.Lock(),
        }
    return {
        "session_id": session_id,
        "camera_id": camera_id,
        "started_at": started_at.isoformat(timespec="seconds"),
        "tracker": "ByteTrack",
        "message": "Live session started. Track IDs are temporary and local to this session.",
    }


@app.post("/api/live/sessions/{session_id}/frame")
def analyze_live_frame(session_id: str, frame: UploadFile = File(...)) -> dict[str, Any]:
    """Analyze one JPEG frame from the browser camera and update live sightings."""
    try:
        session_id = str(uuid.UUID(session_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Live camera session not found.") from exc
    with live_sessions_lock:
        session = live_sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Live camera session has ended.")

    try:
        payload = frame.file.read(3 * 1024 * 1024 + 1)
        if len(payload) > 3 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Live camera frame is too large.")
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=415, detail="The live camera sent an unsupported frame.")

        height, width = image.shape[:2]
        elapsed = max(0.0, time.monotonic() - session["started_monotonic"])
        now = datetime.now().astimezone()
        detections: list[dict[str, Any]] = []
        with session["lock"], inference_lock:
            result = session["model"].track(
                image,
                persist=True,
                tracker="bytetrack.yaml",
                classes=sorted(VEHICLE_CLASSES),
                verbose=False,
            )[0]
            boxes = result.boxes
            if boxes is not None and len(boxes):
                coords = boxes.xyxy.cpu().tolist()
                confidences = boxes.conf.cpu().tolist()
                class_ids = boxes.cls.int().cpu().tolist()
                ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(coords)
                for det_index, (track_id, xyxy, confidence, class_id) in enumerate(zip(ids, coords, confidences, class_ids)):
                    x1, y1, x2, y2 = [int(value) for value in xyxy]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    vehicle_type = str(session["model"].names.get(class_id, f"vehicle {class_id}"))
                    current: dict[str, Any] = {
                        "track_id": int(track_id) if track_id is not None else None,
                        "vehicle_type": vehicle_type,
                        "confidence": round(float(confidence), 3),
                        "bbox": [x1, y1, x2, y2],
                    }
                    if track_id is not None:
                        track_id = int(track_id)
                        record = session["tracks"].setdefault(
                            track_id,
                            {
                                "vehicle_type": vehicle_type,
                                "colour": "unknown",
                                "first_seconds": elapsed,
                                "last_seconds": elapsed,
                                "frames_seen": 0,
                                "confidence_sum": 0.0,
                                "best_area": 0,
                                "best_crop": None,
                                "secondary_colour": "unknown",
                                "colour_confidence": 0.0,
                                "colour_detail": "",
                                "appearance_feature": None,
                                "colour_votes": {},
                            },
                        )
                        record["last_seconds"] = elapsed
                        record["frames_seen"] += 1
                        record["confidence_sum"] += float(confidence)
                        crop = image[y1:y2, x1:x2]
                        body_mask = segmentation_mask(result, det_index, (height, width), (x1, y1, x2, y2))
                        area = max(0, x2 - x1) * max(0, y2 - y1)
                        if area >= 900:
                            update_track_colour(record, crop, body_mask)
                        if area > record["best_area"]:
                            encoded_crop = encode_crop(crop)
                            if encoded_crop:
                                record["best_area"] = area
                                record["best_crop"] = encoded_crop
                                feature = appearance_descriptor(crop)
                                record["appearance_feature"] = feature.tobytes() if feature is not None else None
                        current["colour"] = record["colour"]
                        current["secondary_colour"] = record["secondary_colour"]
                        current["colour_confidence"] = record["colour_confidence"]
                    detections.append(current)

            response_tracks: list[dict[str, Any]] = []
            with db_connect() as connection:
                for track_id, record in sorted(session["tracks"].items()):
                    first_seen = (session["started_at"] + timedelta(seconds=record["first_seconds"])).isoformat(timespec="seconds")
                    last_seen = (session["started_at"] + timedelta(seconds=record["last_seconds"])).isoformat(timespec="seconds")
                    average_confidence = record["confidence_sum"] / max(1, record["frames_seen"])
                    connection.execute(
                        """INSERT OR REPLACE INTO vehicle_tracks
                        (job_id, camera_id, filename, track_id, vehicle_type, colour,
                         first_seen, last_seen, first_seconds, last_seconds, frames_seen,
                         average_confidence, best_crop, created_at, secondary_colour,
                         colour_confidence, colour_detail, appearance_feature)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            session_id, session["camera_id"], "Live browser camera", track_id,
                            record["vehicle_type"], record["colour"], first_seen, last_seen,
                            record["first_seconds"], record["last_seconds"], record["frames_seen"],
                            average_confidence, record["best_crop"],
                            session["started_at"].isoformat(timespec="seconds"),
                            record["secondary_colour"], record["colour_confidence"],
                            record["colour_detail"], record["appearance_feature"],
                        ),
                    )
                    response_tracks.append(
                        {
                            "track_id": track_id,
                            "camera_id": session["camera_id"],
                            "vehicle_type": record["vehicle_type"],
                            "colour": record["colour"],
                            "secondary_colour": record["secondary_colour"],
                            "colour_confidence": record["colour_confidence"],
                            "colour_detail": record["colour_detail"],
                            "first_seen": first_seen,
                            "last_seen": last_seen,
                            "first_seconds": round(record["first_seconds"], 1),
                            "last_seconds": round(record["last_seconds"], 1),
                            "frames_seen": record["frames_seen"],
                            "average_confidence": round(average_confidence, 3),
                            "evidence_crop": crop_data_url(record["best_crop"]),
                        }
                    )
        return {
            "session_id": session_id,
            "camera_id": session["camera_id"],
            "frame_width": width,
            "frame_height": height,
            "detections": detections,
            "tracks": response_tracks,
        }
    finally:
        frame.file.close()


@app.delete("/api/live/sessions/{session_id}")
def stop_live_session(session_id: str) -> dict[str, Any]:
    try:
        session_id = str(uuid.UUID(session_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Live camera session not found.") from exc
    with live_sessions_lock:
        session = live_sessions.pop(session_id, None)
    if session is None:
        return {"stopped": True, "tracks_saved": 0}
    return {"stopped": True, "tracks_saved": len(session["tracks"]), "camera_id": session["camera_id"]}


@app.post("/api/analyze")
def analyze_video(
    file: UploadFile = File(...),
    camera_id: str = Form("CAM-01"),
    clip_start_time: str | None = Form(None),
) -> dict[str, Any]:
    """Detect COCO vehicle classes and track them within one uploaded clip."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Upload an MP4, MOV, AVI, MKV, WEBM, or M4V video.")
    camera_id = camera_id.strip()[:80] or "Unspecified camera"
    clip_start = parse_clip_start(clip_start_time)

    job_id = str(uuid.uuid4())
    temp_path: Path | None = None
    output_path = OUTPUT_DIR / f"{job_id}.mp4"
    capture: cv2.VideoCapture | None = None
    writer: cv2.VideoWriter | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="vehicletrace-", suffix=suffix, delete=False) as temp_file:
            temp_path = Path(temp_file.name)
            total_bytes = 0
            while chunk := file.file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail=f"Video exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")
                temp_file.write(chunk)

        capture = cv2.VideoCapture(str(temp_path))
        if not capture.isOpened():
            raise HTTPException(status_code=422, detail="OpenCV could not read this video file.")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0 or fps > 120:
            fps = 25.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count > MAX_FRAMES:
            raise HTTPException(status_code=413, detail=f"Video has {frame_count} frames; the limit is {MAX_FRAMES}.")

        tracker_model = get_model()
        # Each request gets a new tracker state. IDs must never carry over between clips.
        if tracker_model.predictor is not None:
            tracker_model.predictor.trackers = None
        track_records: dict[int, dict[str, Any]] = {}
        processed_frames = 0

        processed_frames = 0
        inference_frames = 0
        last_detections: list[tuple[int, int, int, int, str, tuple[int, int, int]]] = []

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            processed_frames += 1
            if processed_frames > MAX_FRAMES:
                raise HTTPException(status_code=413, detail=f"Video exceeds the {MAX_FRAMES}-frame processing limit.")
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    raise HTTPException(status_code=500, detail="OpenCV could not create the annotated MP4 output.")

            # ByteTrack sees a sampled frame stream (default 1-in-2); the annotated
            # output still contains every original frame at the source frame rate.
            if (processed_frames - 1) % ANALYSIS_FRAME_STRIDE == 0:
                inference_frames += 1
                with inference_lock:
                    result = tracker_model.track(
                        frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        classes=sorted(VEHICLE_CLASSES),
                        imgsz=640,
                        max_det=80,
                        verbose=False,
                    )[0]
                current_detections: list[tuple[int, int, int, int, str, tuple[int, int, int]]] = []
                boxes = result.boxes
                if boxes is not None and len(boxes):
                    coords = boxes.xyxy.cpu().tolist()
                    confidences = boxes.conf.cpu().tolist()
                    class_ids = boxes.cls.int().cpu().tolist()
                    ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(coords)
                    for det_index, (track_id, xyxy, confidence, class_id) in enumerate(zip(ids, coords, confidences, class_ids)):
                        x1, y1, x2, y2 = [int(value) for value in xyxy]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                        label = str(tracker_model.names.get(class_id, f"vehicle {class_id}"))
                        color = (58, 173, 112)
                        if track_id is not None:
                            track_id = int(track_id)
                            relative_seconds = max(0.0, (processed_frames - 1) / fps)
                            record = track_records.setdefault(
                                track_id,
                                {
                                    "vehicle_type": label,
                                    "colour": "unknown",
                                    "first_seconds": relative_seconds,
                                    "last_seconds": relative_seconds,
                                    "frames_seen": 0,
                                    "confidence_sum": 0.0,
                                    "best_area": 0,
                                    "best_crop": None,
                                    "secondary_colour": "unknown",
                                    "colour_confidence": 0.0,
                                    "colour_detail": "",
                                    "appearance_feature": None,
                                    "colour_votes": {},
                                },
                            )
                            record["last_seconds"] = relative_seconds
                            record["frames_seen"] += 1
                            record["confidence_sum"] += float(confidence)
                            vehicle_crop = frame[y1:y2, x1:x2]
                            area = max(0, x2 - x1) * max(0, y2 - y1)
                            # Colour consensus needs multiple samples, not a costly mask on every frame.
                            if area >= 900 and record["frames_seen"] % 3 == 1:
                                body_mask = segmentation_mask(result, det_index, frame.shape[:2], (x1, y1, x2, y2))
                                update_track_colour(record, vehicle_crop, body_mask)
                            if area > record["best_area"]:
                                encoded_crop = encode_crop(vehicle_crop)
                                if encoded_crop:
                                    previous_best = record["best_area"]
                                    record["best_area"] = area
                                    record["best_crop"] = encoded_crop
                                    if record["appearance_feature"] is None or area >= max(1, previous_best) * 1.25:
                                        feature = appearance_descriptor(vehicle_crop)
                                        record["appearance_feature"] = feature.tobytes() if feature is not None else None
                        id_text = f" #{int(track_id)}" if track_id is not None else ""
                        display = f"{label}{id_text} {float(confidence):.2f}"
                        current_detections.append((x1, y1, x2, y2, display, color))
                last_detections = current_detections

            # Reuse the latest boxes on intervening frames to keep the output video
            # continuous without running another expensive neural inference pass.
            for x1, y1, x2, y2, display, color in last_detections:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, display, (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            writer.write(frame)

        if processed_frames == 0 or writer is None:
            raise HTTPException(status_code=422, detail="The uploaded video contains no readable frames.")

        capture.release()
        capture = None
        writer.release()
        writer = None

        original_filename = Path(file.filename or "video").name
        created_at = datetime.now().astimezone().isoformat(timespec="seconds")
        tracks: list[dict[str, Any]] = []
        with db_connect() as connection:
            for track_id, record in sorted(track_records.items()):
                first_seen = display_time(record["first_seconds"], clip_start)
                last_seen = display_time(record["last_seconds"], clip_start)
                average_confidence = record["confidence_sum"] / max(1, record["frames_seen"])
                connection.execute(
                    """INSERT OR REPLACE INTO vehicle_tracks
                    (job_id, camera_id, filename, track_id, vehicle_type, colour,
                     first_seen, last_seen, first_seconds, last_seconds, frames_seen,
                     average_confidence, best_crop, created_at, secondary_colour,
                     colour_confidence, colour_detail, appearance_feature)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        job_id, camera_id, original_filename, track_id,
                        record["vehicle_type"], record["colour"], first_seen, last_seen,
                        record["first_seconds"], record["last_seconds"], record["frames_seen"],
                        average_confidence, record["best_crop"], created_at,
                        record["secondary_colour"], record["colour_confidence"],
                        record["colour_detail"], record["appearance_feature"],
                    ),
                )
                tracks.append(
                    {
                        "track_id": track_id,
                        "camera_id": camera_id,
                        "vehicle_type": record["vehicle_type"],
                        "colour": record["colour"],
                        "secondary_colour": record["secondary_colour"],
                        "colour_confidence": record["colour_confidence"],
                        "colour_detail": record["colour_detail"],
                        "first_seen": first_seen,
                        "last_seen": last_seen,
                        "first_seconds": round(record["first_seconds"], 2),
                        "last_seconds": round(record["last_seconds"], 2),
                        "frames_seen": record["frames_seen"],
                        "average_confidence": round(average_confidence, 3),
                        "evidence_crop": crop_data_url(record["best_crop"]),
                    }
                )

        cleanup_old_outputs()
        return {
            "job_id": job_id,
            "filename": original_filename,
            "camera_id": camera_id,
            "model": MODEL_NAME,
            "tracker": "ByteTrack",
            "class_filter": ["car", "motorcycle", "bus", "truck"],
            "video_fps": round(fps, 2),
            "frames_processed": processed_frames,
            "inference_frames": inference_frames,
            "analysis_frame_stride": ANALYSIS_FRAME_STRIDE,
            "unique_clip_tracks": len(tracks),
            "annotated_video_url": f"/api/jobs/{job_id}/video",
            "tracks": tracks,
            "privacy_note": "Track IDs are local to this uploaded clip. Colour is aggregated across usable frame crops. Cross-camera results are separate appearance-based candidates requiring human review; they are not verified identities. License plates are not read.",
        }
    except Exception:
        # Release OpenCV's writer before removing its output. Windows keeps
        # the MP4 locked until release(), which otherwise masks the real error.
        if capture is not None:
            capture.release()
            capture = None
        if writer is not None:
            writer.release()
            writer = None
        output_path.unlink(missing_ok=True)
        raise
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        file.file.close()


@app.get("/api/jobs/{job_id}/video")
def annotated_video(job_id: str) -> FileResponse:
    try:
        safe_job_id = str(uuid.UUID(job_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Annotated clip not found.") from exc
    path = OUTPUT_DIR / f"{safe_job_id}.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Annotated clip has expired or was not found.")
    return FileResponse(path, media_type="video/mp4", filename=f"vehicletrace-{safe_job_id}.mp4")


@app.get("/api/tracks")
def search_tracks(
    vehicle_type: str | None = Query(None, max_length=30),
    colour: str | None = Query(None, max_length=30),
    camera_id: str | None = Query(None, max_length=80),
    after_seconds: float | None = Query(None, ge=0),
    before_seconds: float | None = Query(None, ge=0),
    job_id: str | None = Query(None, max_length=36),
) -> dict[str, Any]:
    """Search indexed sightings by broad vehicle attributes and clip time."""
    clauses: list[str] = []
    values: list[Any] = []
    for column, value in (("vehicle_type", vehicle_type), ("colour", colour), ("camera_id", camera_id)):
        if value:
            clauses.append(f"lower({column}) LIKE ?")
            values.append(f"%{value.strip().lower()}%")
    if after_seconds is not None:
        clauses.append("last_seconds >= ?")
        values.append(after_seconds)
    if before_seconds is not None:
        clauses.append("first_seconds <= ?")
        values.append(before_seconds)
    if job_id:
        try:
            values.append(str(uuid.UUID(job_id)))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Clip ID is not valid.") from exc
        clauses.append("job_id = ?")

    query = "SELECT * FROM vehicle_tracks"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY created_at DESC, first_seconds ASC LIMIT 100"
    with db_connect() as connection:
        rows = connection.execute(query, values).fetchall()
    return {"count": len(rows), "tracks": [serialize_track(row) for row in rows]}


@app.get("/api/reid/matches")
def cross_camera_matches(
    min_score: float = Query(0.58, ge=0.0, le=1.0),
    limit: int = Query(50, ge=1, le=200),
) -> dict[str, Any]:
    """Return cross-camera appearance candidates. Results are not verified identities."""
    with db_connect() as connection:
        rows = connection.execute(
            "SELECT id, job_id, camera_id, filename, track_id, vehicle_type, colour, "
            "secondary_colour, colour_confidence, first_seen, last_seen, frames_seen, "
            "average_confidence, best_crop, appearance_feature, created_at "
            "FROM vehicle_tracks WHERE appearance_feature IS NOT NULL "
            "ORDER BY created_at DESC LIMIT 500"
        ).fetchall()
    candidates = []
    items = [dict(row) for row in rows]
    for i, left in enumerate(items):
        for right in items[i + 1:]:
            if left["camera_id"].strip().lower() == right["camera_id"].strip().lower():
                continue
            if left["job_id"] == right["job_id"]:
                # Same uploaded clip with different camera labels is not independent cross-camera evidence.
                continue
            if left["vehicle_type"] != right["vehicle_type"]:
                continue
            # Compare only recent indexing sessions; old unrelated footage should not be mixed.
            try:
                created_a = datetime.fromisoformat(left["created_at"])
                created_b = datetime.fromisoformat(right["created_at"])
                if abs((created_a - created_b).total_seconds()) > 24 * 60 * 60:
                    continue
            except (TypeError, ValueError):
                continue
            score = cosine_similarity(left["appearance_feature"], right["appearance_feature"])
            colour_bonus = 0.08 if left["colour"] == right["colour"] and left["colour"] != "unknown" else 0.0
            score = min(1.0, score * 0.92 + colour_bonus)
            if score < min_score:
                continue
            candidates.append({
                "camera_a": left["camera_id"], "camera_b": right["camera_id"],
                "filename_a": left["filename"], "filename_b": right["filename"],
                "track_a": left["track_id"], "track_b": right["track_id"],
                "vehicle_type": left["vehicle_type"],
                "colour_a": left["colour"], "colour_b": right["colour"],
                "secondary_colour_a": left["secondary_colour"],
                "secondary_colour_b": right["secondary_colour"],
                "colour_confidence_a": left["colour_confidence"],
                "colour_confidence_b": right["colour_confidence"],
                "similarity": round(score, 3),
                "status": "candidate_for_human_review",
                "warning": "Appearance similarity is not proof of vehicle identity.",
                "evidence_a": crop_data_url(left["best_crop"]),
                "evidence_b": crop_data_url(right["best_crop"]),
            })
    candidates.sort(key=lambda item: item["similarity"], reverse=True)
    return {"count": min(len(candidates), limit), "method": reid_engine_status()["engine"], "trained_model": reid_engine_status()["trained"], "experimental": True, "matches": candidates[:limit]}


@app.get("/api/ai/status")
def ai_status():
    """Report configured local/cloud AI providers without exposing secrets."""
    ollama_url = os.getenv("OLLAMA_URL", "https://ollama.com").rstrip("/")
    ollama_key_set = bool(os.getenv("OLLAMA_API_KEY", "").strip())
    ollama_cloud = "ollama.com" in ollama_url.lower()
    return {
        "default_provider": os.getenv("AI_PROVIDER", "gemini"),
        "ollama": {"configured": ollama_key_set if ollama_cloud else bool(ollama_url), "model": os.getenv("OLLAMA_MODEL", "gemma4:31b"), "url": ollama_url, "api_key_set": ollama_key_set},
        "gemini": {"configured": bool(os.getenv("GEMINI_API_KEY", "").strip()), "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), "api_key_set": bool(os.getenv("GEMINI_API_KEY", "").strip())},
        "reid": reid_engine_status(),
        "colour": "YOLO instance segmentation + masked multi-frame aggregation",
    }


@app.post("/api/ai/chat")
def ai_chat(payload: dict[str, Any]):
    """Campus Vision assistant. Provider is selected per request: ollama or gemini."""
    provider = str(payload.get("provider") or os.getenv("AI_PROVIDER", "gemini")).lower()
    prompt = str(payload.get("message", "")).strip()
    if not prompt or len(prompt) > 12000:
        raise HTTPException(status_code=400, detail="Enter a message up to 12,000 characters.")
    system = "You are the Campus Vision AI assistant. Help interpret vehicle sightings, colour estimates, Re-ID candidate limitations, and application operation. Never claim appearance similarity proves identity. Do not infer a person's identity."
    if provider == "ollama":
        base = os.getenv("OLLAMA_URL", "https://ollama.com").rstrip('/')
        body = {"model": os.getenv("OLLAMA_MODEL", "gemma4:31b"), "messages": [{"role":"system","content":system},{"role":"user","content":prompt}], "stream":False}
        url = base + "/api/chat"
        ollama_key = os.getenv("OLLAMA_API_KEY", "").strip()
        if "ollama.com" in base.lower() and not ollama_key:
            raise HTTPException(status_code=503, detail="OLLAMA_API_KEY is not configured. Add your Ollama Cloud API key in Render environment variables.")
    elif provider in ("gemini", "google", "google_ai_studio"):
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured. Add it to .env and restart the API.")
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={key}"
        body = {"systemInstruction":{"parts":[{"text":system}]},"contents":[{"role":"user","parts":[{"text":prompt}]}],"generationConfig":{"temperature":0.3}}
    else:
        raise HTTPException(status_code=400, detail="Provider must be 'ollama' or 'gemini'.")
    request_headers = {"Content-Type": "application/json"}
    if provider == "ollama" and ollama_key:
        request_headers["Authorization"] = f"Bearer {ollama_key}"
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=request_headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=int(os.getenv("AI_TIMEOUT_SECONDS", "90"))) as response:
            data = json.loads(response.read().decode())
        if provider == "ollama":
            answer = data.get("message", {}).get("content", "")
        else:
            answer = "".join(part.get("text", "") for part in data.get("candidates", [{}])[0].get("content", {}).get("parts", []))
        return {"provider": provider, "model": body.get("model", os.getenv("GEMINI_MODEL", "gemini-2.5-flash")), "answer": answer}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:1200]
        raise HTTPException(status_code=502, detail=f"{provider} request failed ({exc.code}): {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise HTTPException(status_code=503, detail=f"Could not reach {provider}. Check that Ollama is running or that Gemini has internet access: {exc}") from exc
    except (KeyError, IndexError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Unexpected response from {provider}.") from exc


# Serve the dashboard and API from the same Render web service (one public origin).
# Mount last so API routes above retain priority.
if SITE_DIR.is_dir():
    app.mount("/", StaticFiles(directory=SITE_DIR, html=True), name="campus-vision-site")
