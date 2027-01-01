"""Configuration, model registry, and severity metadata for PotholeAI."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
SAMPLES_DIR = ROOT_DIR / "samples"
UPLOADS_DIR = ROOT_DIR / "uploads"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FRONTEND_DIR = ROOT_DIR / "frontend"
DB_PATH = OUTPUTS_DIR / "potholeai.db"

for _d in (MODELS_DIR, SAMPLES_DIR, UPLOADS_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MAX_IMAGE_BYTES = 25 * 1024 * 1024      # 25 MB
MAX_VIDEO_BYTES = 250 * 1024 * 1024     # 250 MB

# Damage taxonomy mapping raw model labels -> rich civic metadata
DAMAGE_TAXONOMY: dict[str, dict] = {
    "pothole": {
        "code": "D40",
        "label": "Pothole",
        "description": "Localized cavity or bowl-shaped asphalt failure exposing sub-base.",
        "weight": 1.00,
        "repair_method": "Full-depth hot-mix asphalt patch (cold-mix temp if wet)",
        "cost_range_usd": (85, 290),
    },
    "D40": {
        "code": "D40",
        "label": "Pothole",
        "description": "Localized cavity or bowl-shaped asphalt failure exposing sub-base.",
        "weight": 1.00,
        "repair_method": "Full-depth hot-mix asphalt patch (cold-mix temp if wet)",
        "cost_range_usd": (85, 290),
    },
    "D20": {
        "code": "D20",
        "label": "Alligator Crack",
        "description": "Interconnected fatigue cracking indicating base structural distress.",
        "weight": 0.85,
        "repair_method": "Mill & overlay structural resurfacing or base stabilization",
        "cost_range_usd": (140, 420),
    },
    "D10": {
        "code": "D10",
        "label": "Transverse Crack",
        "description": "Crack running roughly perpendicular to road centerline (thermal stress).",
        "weight": 0.58,
        "repair_method": "Rout and seal with rubberized crack sealant",
        "cost_range_usd": (35, 110),
    },
    "D00": {
        "code": "D00",
        "label": "Longitudinal Crack",
        "description": "Crack running parallel to traffic lane (joint fatigue or settlement).",
        "weight": 0.52,
        "repair_method": "Clean and apply hot-pour crack sealant",
        "cost_range_usd": (30, 95),
    },
}

DEFAULT_DAMAGE_META = {
    "code": "DMG",
    "label": "Road Damage",
    "description": "Detected surface defect requiring field inspection.",
    "weight": 0.75,
    "repair_method": "Field inspection and targeted asphalt repair",
    "cost_range_usd": (60, 180),
}

MODEL_REGISTRY: dict[str, dict] = {
    "pothole": {
        "id": "pothole",
        "name": "Pothole Specialist",
        "architecture": "YOLOv8s",
        "weights": MODELS_DIR / "pothole_yolov8s.pt",
        "source": "peterhdd/pothole-detection-yolov8",
        "classes": ["Pothole"],
        "class_map": {"0": "pothole", "pothole": "pothole"},
        "description": "High-recall single-class detector trained specifically for road potholes.",
        "default_conf": 0.25,
    },
    "rdd2022": {
        "id": "rdd2022",
        "name": "Road Damage Multi-Class",
        "architecture": "YOLO11n · RDD2022",
        "weights": MODELS_DIR / "road_damage_yolo11n.pt",
        "source": "SawantTej/road-damage-yolo",
        "classes": ["Longitudinal Crack (D00)", "Transverse Crack (D10)", "Alligator Crack (D20)", "Pothole (D40)"],
        "class_map": {"D00": "D00", "D10": "D10", "D20": "D20", "D40": "D40"},
        "description": "Fast multi-class detector identifying potholes and 3 structural crack types.",
        "default_conf": 0.25,
    },
    "ensemble": {
        "id": "ensemble",
        "name": "Dual-Model Ensemble",
        "architecture": "YOLOv8s + YOLO11n",
        "weights": None,
        "source": "Fused pothole specialist + RDD2022 crack detector",
        "classes": ["Pothole (D40)", "Alligator Crack (D20)", "Transverse Crack (D10)", "Longitudinal Crack (D00)"],
        "class_map": {},
        "description": "Combines both models with IoU fusion for maximum pothole recall plus crack classification.",
        "default_conf": 0.25,
    },
}

SEVERITY_TIERS: dict[str, dict] = {
    "Low": {
        "min_score": 0,
        "hex": "#22c55e",
        "bgr": (94, 197, 34),
        "priority": "P4 · Monitor",
        "sla": "30 days",
        "pci_penalty": 4,
    },
    "Moderate": {
        "min_score": 30,
        "hex": "#f59e0b",
        "bgr": (11, 158, 245),
        "priority": "P3 · Scheduled",
        "sla": "14 days",
        "pci_penalty": 10,
    },
    "High": {
        "min_score": 56,
        "hex": "#f97316",
        "bgr": (22, 115, 249),
        "priority": "P2 · Urgent",
        "sla": "72 hours",
        "pci_penalty": 20,
    },
    "Critical": {
        "min_score": 78,
        "hex": "#ef4444",
        "bgr": (68, 68, 239),
        "priority": "P1 · Immediate",
        "sla": "24 hours",
        "pci_penalty": 34,
    },
}

REPORT_STATUSES = ["Unreported", "Reported", "Verified", "Dispatched", "Resolved"]
