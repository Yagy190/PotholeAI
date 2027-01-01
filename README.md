# PotholeAI — Road Damage Detector & Civic Triage

Real-world computer vision application using **YOLO** object detection (`YOLOv8s` + `YOLO11n · RDD2022`) to detect potholes and road cracks from **images, videos, or a live camera**, draw bounding boxes, estimate **0–100 severity scores**, compute a **Road Condition Index (PCI)**, and generate **civic 311 inspection reports** (PDF, CSV, JSON).

## Why It Matters
Unreported road damage leads to accidents, vehicle suspension/tire damage, and delayed municipal repairs. PotholeAI turns ordinary smartphone photos or dashcam clips into prioritized, budgeted work orders for public works teams.

## Features
- **Dual Pretrained YOLO Models** (bundled in `models/`):
  - **Pothole Specialist (`YOLOv8s`)** — `peterhdd/pothole-detection-yolov8` (single-class high-recall pothole detector).
  - **Multi-Class Road Damage (`YOLO11n · RDD2022`)** — `SawantTej/road-damage-yolo` (`D00` Longitudinal Crack, `D10` Transverse Crack, `D20` Alligator Crack, `D40` Pothole).
  - **Dual-Model Ensemble** — IoU-fused detections combining high pothole recall with multi-class crack classification.
- **Explainable Severity Estimation (0–100)**:
  - **45%** Normalized bounding-box area (nonlinear curve)
  - **25%** Perspective lane-proximity weighting (closer to tires & lane center)
  - **15%** Surface distress proxy (Laplacian edge fragmentation & cavity shadow contrast)
  - **15%** Structural damage class weight & YOLO confidence
  - Maps to **Low (P4)**, **Moderate (P3)**, **High (P2)**, **Critical (P1)** with SLA windows, recommended repair method, and indicative repair cost ranges.
- **Image, Video & Live Camera Modes**:
  - Drag-and-drop or `Ctrl+V` clipboard paste image upload with **Interactive SVG Box Inspector**, **Annotated**, **Severity Heatmap**, and **Original** views.
  - Asynchronous **Video Processing** with `<progress>` tracking, multi-frame **IoU deduplication**, peak-severity snapshot gallery, interactive **severity timeline markers**, and browser-playable **H.264 MP4** output (`imageio-ffmpeg`).
  - Optional **Live Camera** scanning via `getUserMedia`.
- **Civic 311 Workflow & Exports**:
  - SQLite persistence (`outputs/potholeai.db`) with ticket IDs, street location, GPS coordinates, notes, and status workflow (`Unreported` → `Reported` → `Verified` → `Dispatched` → `Resolved`).
  - One-click **PDF Inspection Report** (ReportLab with embedded annotated photo), **CSV**, and **JSON** exports.
- **Ready-to-Test Samples** included in `samples/` (`sample_severe_pothole.jpg`, `sample_multi_damage.jpg`, `sample_wet_pothole.jpg`, and `sample_road_demo.mp4`).

## Project Structure
```
PotholeAI/
├── backend/
│   ├── config.py        # Paths, model registry, taxonomy, severity tiers
│   ├── detector.py      # YOLO inference, severity scoring, annotation, IoU tracking, H.264 video
│   ├── exporter.py      # PDF / CSV / JSON report generators
│   ├── storage.py       # SQLite persistence & dashboard stats
│   └── main.py          # FastAPI REST API + static frontend server
├── frontend/
│   ├── index.html       # Semantic SPA
│   ├── styles.css       # Asphalt dark civic-tech dashboard CSS
│   └── app.js           # Upload, video polling, live camera, SVG box overlay, 311 modals
├── models/              # Pretrained YOLO weights (pothole_yolov8s.pt, road_damage_yolo11n.pt)
├── samples/             # Sample road images & demo dashcam clip
├── outputs/             # Annotated outputs, reports & SQLite database
├── uploads/             # Uploaded videos
├── requirements.txt
└── run.bat              # One-click Windows launcher
```

## Quick Start
```bash
cd C:\Users\lenovo\projects\PotholeAI
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Or simply double-click `run.bat`, then open **http://127.0.0.1:8000**.

## Key API Endpoints
| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Health check & model availability |
| `GET` | `/api/models` | List configured YOLO models |
| `GET` | `/api/samples` | List built-in demo images/video |
| `POST` | `/api/detect/image` | Upload & analyze a road image |
| `POST` | `/api/detect/video` | Start async YOLO video analysis job |
| `GET` | `/api/jobs/{job_id}` | Poll video processing progress |
| `POST` | `/api/detect/frame` | Single-frame webcam inference |
| `GET` | `/api/inspections` | Filterable inspection & 311 report history |
| `PATCH` | `/api/inspections/{id}` | Update civic location, GPS, notes, or status |
| `GET` | `/api/inspections/{id}/export/{fmt}` | Export as `pdf`, `csv`, or `json` |
