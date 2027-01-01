"""FastAPI backend for PotholeAI - Road Damage Detector."""

from __future__ import annotations

import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import (
    ALLOWED_IMAGE_EXTS,
    ALLOWED_VIDEO_EXTS,
    FRONTEND_DIR,
    MAX_IMAGE_BYTES,
    MAX_VIDEO_BYTES,
    MODEL_REGISTRY,
    OUTPUTS_DIR,
    REPORT_STATUSES,
    SAMPLES_DIR,
    SEVERITY_TIERS,
    UPLOADS_DIR,
)
from .detector import detect_image, detect_video, get_model, preload_models
from .exporter import export_csv_bytes, export_json_bytes, export_pdf_bytes
from .storage import (
    delete_inspection,
    get_dashboard_stats,
    get_inspection,
    init_db,
    list_inspections,
    save_inspection,
    update_civic_report,
)

init_db()


def _warmup_models() -> None:
    """Warm both YOLO models in the background so the first request responds fast."""
    dummy = np.zeros((320, 320, 3), dtype=np.uint8)
    for mk in ("pothole", "rdd2022"):
        try:
            m = get_model(mk)
            m.predict(source=dummy, imgsz=320, verbose=False)
        except Exception:
            pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_warmup_models, daemon=True).start()
    yield


app = FastAPI(title="PotholeAI – Road Damage Detector", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount generated assets, samples, and frontend static files
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")
    return img


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "models_available": preload_models(),
        "report_statuses": REPORT_STATUSES,
        "severity_tiers": {
            k: {"min_score": v["min_score"], "hex": v["hex"], "priority": v["priority"], "sla": v["sla"]}
            for k, v in SEVERITY_TIERS.items()
        },
    }


@app.get("/api/models")
def get_models() -> dict[str, Any]:
    avail = preload_models()
    models = []
    for key, cfg in MODEL_REGISTRY.items():
        models.append(
            {
                "id": cfg["id"],
                "name": cfg["name"],
                "architecture": cfg["architecture"],
                "source": cfg["source"],
                "classes": cfg["classes"],
                "description": cfg["description"],
                "default_conf": cfg["default_conf"],
                "available": avail.get(key, False),
            }
        )
    return {"models": models}


@app.get("/api/samples")
def get_samples() -> dict[str, Any]:
    items = []
    label_map = {
        "sample_severe_pothole.jpg": ("Severe Lane Pothole", "Deep crater with exposed gravel in urban lane", "image"),
        "sample_multi_damage.jpg": ("Multi-Defect Road", "Alligator cracks, transverse crack & potholes", "image"),
        "sample_wet_pothole.jpg": ("Rain-Filled Potholes", "Water-filled street craters after rainfall", "image"),
        "sample_road_demo.mp4": ("Road Inspection Clip", "Simulated dashcam pass over damaged asphalt", "video"),
    }
    for p in sorted(SAMPLES_DIR.iterdir()):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in ALLOWED_IMAGE_EXTS:
            mtype = "image"
        elif ext in ALLOWED_VIDEO_EXTS:
            mtype = "video"
        else:
            continue
        title, desc, _ = label_map.get(p.name, (p.stem.replace("_", " ").title(), "Sample road media", mtype))
        items.append(
            {
                "filename": p.name,
                "title": title,
                "description": desc,
                "media_type": mtype,
                "url": f"/samples/{p.name}",
                "size_kb": round(p.stat().st_size / 1024, 1),
            }
        )
    return {"samples": items}


@app.get("/api/stats")
def stats() -> dict[str, Any]:
    return get_dashboard_stats()


@app.post("/api/detect/image")
async def api_detect_image(
    file: UploadFile = File(...),
    model_key: str = Form("ensemble"),
    conf: float = Form(0.25),
    location_text: str = Form(""),
    latitude: str = Form(""),
    longitude: str = Form(""),
    notes: str = Form(""),
) -> dict[str, Any]:
    fname = file.filename or "upload.jpg"
    ext = Path(fname).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported image format: {ext}")
    raw = await file.read()
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 25 MB limit.")
    img = _decode_image_bytes(raw)
    conf_clamped = max(0.05, min(0.95, float(conf)))

    result = detect_image(img, filename=fname, model_key=model_key, conf=conf_clamped, save_files=True)
    result["location_text"] = location_text.strip()[:240]
    result["notes"] = notes.strip()[:2000]
    try:
        result["latitude"] = float(latitude) if latitude.strip() else None
        result["longitude"] = float(longitude) if longitude.strip() else None
    except ValueError:
        result["latitude"] = None
        result["longitude"] = None

    saved = save_inspection(result)
    return saved


@app.post("/api/detect/frame")
async def api_detect_frame(
    file: UploadFile = File(...),
    model_key: str = Form("pothole"),
    conf: float = Form(0.30),
) -> dict[str, Any]:
    """Fast detection endpoint for live webcam frames (does not clutter SQLite history)."""
    raw = await file.read()
    img = _decode_image_bytes(raw)
    conf_clamped = max(0.05, min(0.95, float(conf)))
    result = detect_image(img, filename="camera_frame.jpg", model_key=model_key, conf=conf_clamped, save_files=False)
    return {
        "inference_ms": result["inference_ms"],
        "detections": result["detections"],
        "summary": result["summary"],
        "image_width": img.shape[1],
        "image_height": img.shape[0],
    }


class SampleRequest(BaseModel):
    filename: str
    model_key: str = "ensemble"
    conf: float = 0.25
    frame_stride: int = 3


@app.post("/api/detect/sample")
def api_detect_sample(req: SampleRequest) -> dict[str, Any]:
    safe_name = Path(req.filename).name
    sample_path = SAMPLES_DIR / safe_name
    if not sample_path.exists() or not sample_path.is_file():
        raise HTTPException(status_code=404, detail="Sample file not found.")
    ext = sample_path.suffix.lower()
    conf_clamped = max(0.05, min(0.95, float(req.conf)))

    if ext in ALLOWED_IMAGE_EXTS:
        img = cv2.imread(str(sample_path))
        if img is None:
            raise HTTPException(status_code=500, detail="Could not read sample image.")
        result = detect_image(img, filename=safe_name, model_key=req.model_key, conf=conf_clamped, save_files=True)
        return save_inspection(result)

    if ext in ALLOWED_VIDEO_EXTS:
        job_id = _launch_video_job(sample_path, safe_name, req.model_key, conf_clamped, req.frame_stride)
        return {"job_id": job_id, "status": "queued", "media_type": "video"}

    raise HTTPException(status_code=400, detail="Unsupported sample type.")


def _launch_video_job(
    video_path: Path,
    filename: str,
    model_key: str,
    conf: float,
    frame_stride: int,
    location_text: str = "",
    notes: str = "",
) -> str:
    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0.0,
            "message": "Queued for YOLO video analysis…",
            "frames_read": 0,
            "frames_total": 0,
            "result": None,
            "error": None,
        }

    def _run() -> None:
        def _cb(pct: float, msg: str, cur: int, tot: int) -> None:
            with _JOBS_LOCK:
                _JOBS[job_id].update(
                    {
                        "status": "processing",
                        "progress": round(pct, 1),
                        "message": msg,
                        "frames_read": cur,
                        "frames_total": tot,
                    }
                )

        try:
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "processing"
                _JOBS[job_id]["message"] = "Loading YOLO model…"
            res = detect_video(
                video_path=video_path,
                filename=filename,
                model_key=model_key,
                conf=conf,
                frame_stride=frame_stride,
                progress_cb=_cb,
            )
            res["location_text"] = location_text.strip()[:240]
            res["notes"] = notes.strip()[:2000]
            saved = save_inspection(res)
            with _JOBS_LOCK:
                _JOBS[job_id].update(
                    {
                        "status": "completed",
                        "progress": 100.0,
                        "message": f"Detected {saved['summary']['total_detections']} unique hazards.",
                        "result": saved,
                    }
                )
        except Exception as exc:
            with _JOBS_LOCK:
                _JOBS[job_id].update(
                    {
                        "status": "failed",
                        "message": str(exc),
                        "error": str(exc),
                    }
                )

    _EXECUTOR.submit(_run)
    return job_id


@app.post("/api/detect/video")
async def api_detect_video(
    file: UploadFile = File(...),
    model_key: str = Form("pothole"),
    conf: float = Form(0.25),
    frame_stride: int = Form(3),
    location_text: str = Form(""),
    notes: str = Form(""),
) -> dict[str, Any]:
    fname = file.filename or "road_video.mp4"
    ext = Path(fname).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {ext}")

    save_name = f"{uuid.uuid4().hex[:10]}{ext}"
    dst = UPLOADS_DIR / save_name
    size = 0
    with dst.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_VIDEO_BYTES:
                out.close()
                dst.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="Video exceeds 250 MB limit.")
            out.write(chunk)

    conf_clamped = max(0.05, min(0.95, float(conf)))
    job_id = _launch_video_job(dst, fname, model_key, conf_clamped, frame_stride, location_text, notes)
    return {"job_id": job_id, "status": "queued", "media_type": "video"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return dict(job)


@app.get("/api/inspections")
def api_list_inspections(
    limit: int = Query(100, ge=1, le=500),
    severity: str | None = Query(None),
    status: str | None = Query(None),
    media_type: str | None = Query(None),
) -> dict[str, Any]:
    return {"inspections": list_inspections(limit=limit, severity=severity, status=status, media_type=media_type)}


@app.get("/api/inspections/{inspection_id}")
def api_get_inspection(inspection_id: str) -> dict[str, Any]:
    rec = get_inspection(inspection_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return rec


class CivicReportUpdate(BaseModel):
    location_text: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    notes: str | None = None
    report_status: str | None = None


@app.patch("/api/inspections/{inspection_id}")
def api_update_inspection(inspection_id: str, body: CivicReportUpdate) -> dict[str, Any]:
    updated = update_civic_report(
        inspection_id=inspection_id,
        location_text=body.location_text,
        latitude=body.latitude,
        longitude=body.longitude,
        notes=body.notes,
        report_status=body.report_status,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return updated


@app.delete("/api/inspections/{inspection_id}")
def api_delete_inspection(inspection_id: str) -> dict[str, Any]:
    ok = delete_inspection(inspection_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    # Clean up generated output files belonging to this inspection
    for p in OUTPUTS_DIR.glob(f"{inspection_id}_*"):
        p.unlink(missing_ok=True)
    return {"deleted": True, "id": inspection_id}


@app.get("/api/inspections/{inspection_id}/export/{fmt}")
def api_export_inspection(inspection_id: str, fmt: str) -> Response:
    rec = get_inspection(inspection_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    ticket = rec.get("ticket_id") or inspection_id
    fmt_l = fmt.lower()
    if fmt_l == "json":
        return Response(
            content=export_json_bytes(rec),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="PotholeAI_{ticket}.json"'},
        )
    if fmt_l == "csv":
        return Response(
            content=export_csv_bytes(rec),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="PotholeAI_{ticket}.csv"'},
        )
    if fmt_l == "pdf":
        return Response(
            content=export_pdf_bytes(rec),
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="PotholeAI_{ticket}.pdf"'},
        )
    raise HTTPException(status_code=400, detail="Format must be one of: pdf, csv, json.")
