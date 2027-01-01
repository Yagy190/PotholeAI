"""YOLO road damage detection, perspective-aware severity estimation, and video tracking."""

from __future__ import annotations

import math
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from ultralytics import YOLO

from .config import (
    DAMAGE_TAXONOMY,
    DEFAULT_DAMAGE_META,
    MODEL_REGISTRY,
    OUTPUTS_DIR,
    SEVERITY_TIERS,
)

_MODEL_CACHE: dict[str, YOLO] = {}
_MODEL_LOCK = threading.Lock()


def get_model(model_key: str) -> YOLO:
    """Thread-safe lazy loader for a cached YOLO model."""
    if model_key not in MODEL_REGISTRY or model_key == "ensemble":
        raise ValueError(f"Unknown single model key: {model_key}")
    with _MODEL_LOCK:
        if model_key not in _MODEL_CACHE:
            weights_path: Path = MODEL_REGISTRY[model_key]["weights"]
            if not weights_path.exists():
                raise FileNotFoundError(f"Model weights not found at {weights_path}")
            _MODEL_CACHE[model_key] = YOLO(str(weights_path))
        return _MODEL_CACHE[model_key]


def preload_models() -> dict[str, bool]:
    """Check which model files exist on disk without forcing heavy startup load."""
    status: dict[str, bool] = {}
    for key, cfg in MODEL_REGISTRY.items():
        if key == "ensemble":
            status[key] = (
                MODEL_REGISTRY["pothole"]["weights"].exists()
                and MODEL_REGISTRY["rdd2022"]["weights"].exists()
            )
        else:
            status[key] = bool(cfg["weights"] and cfg["weights"].exists())
    return status


def _resolve_damage_meta(model_key: str, raw_name: str) -> dict[str, Any]:
    cfg = MODEL_REGISTRY.get(model_key, {})
    mapped = cfg.get("class_map", {}).get(str(raw_name), str(raw_name))
    return DAMAGE_TAXONOMY.get(mapped, DAMAGE_TAXONOMY.get(str(raw_name).lower(), DEFAULT_DAMAGE_META))


def _iou(a: list[int] | list[float], b: list[int] | list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _severity_tier(score: float) -> str:
    if score >= SEVERITY_TIERS["Critical"]["min_score"]:
        return "Critical"
    if score >= SEVERITY_TIERS["High"]["min_score"]:
        return "High"
    if score >= SEVERITY_TIERS["Moderate"]["min_score"]:
        return "Moderate"
    return "Low"


def _compute_surface_distress(bgr: np.ndarray, box: list[int]) -> tuple[float, float]:
    """Compute (texture_roughness_0_100, cavity_depth_proxy_0_100) from local pixels."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return 45.0, 40.0

    roi = bgr[y1:y2, x1:x2]
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Outer collar patch for relative comparison against surrounding asphalt
    pad_x = max(8, int((x2 - x1) * 0.25))
    pad_y = max(8, int((y2 - y1) * 0.25))
    ox1, oy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    ox2, oy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    outer = cv2.cvtColor(bgr[oy1:oy2, ox1:ox2], cv2.COLOR_BGR2GRAY)

    # Edge fragmentation via Laplacian variance (crumbling gravel / deep edges)
    lap_roi = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())
    lap_out = float(cv2.Laplacian(outer, cv2.CV_64F).var())
    rough_ratio = lap_roi / max(lap_out, 25.0)
    # Map ratio + absolute roughness into 0-100
    rough_score = min(100.0, max(15.0, (rough_ratio * 38.0) + min(45.0, lap_roi / 28.0)))

    # Cavity shadow / luminance contrast (darker interior vs surrounding asphalt)
    roi_mean = float(np.mean(gray_roi))
    # Estimate collar brightness excluding inner ROI
    mask = np.ones(outer.shape, dtype=bool)
    mask[(y1 - oy1) : (y2 - oy1), (x1 - ox1) : (x2 - ox1)] = False
    collar_pixels = outer[mask]
    if collar_pixels.size >= 20:
        collar_mean = float(np.mean(collar_pixels))
        drop = max(0.0, collar_mean - roi_mean)
        # Water-filled potholes can be brighter (specular reflection), so also use absolute diff
        contrast = max(drop, abs(collar_mean - roi_mean) * 0.65)
        # Also reward high internal std-dev (exposed aggregate / jagged edges)
        internal_std = float(np.std(gray_roi))
        depth_score = min(100.0, max(12.0, contrast * 1.45 + internal_std * 0.6))
    else:
        depth_score = min(100.0, max(20.0, float(np.std(gray_roi)) * 1.6))

    return round(rough_score, 1), round(depth_score, 1)


def compute_severity(
    box: list[int],
    frame_shape: tuple[int, ...],
    meta: dict[str, Any],
    confidence: float,
    bgr: np.ndarray,
    det_id: int,
    source_model: str,
) -> dict[str, Any]:
    """Compute explainable composite 0-100 severity score and civic repair metadata."""
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, max(x1 + 1, x2)), min(h, max(y1 + 1, y2))

    bw, bh = x2 - x1, y2 - y1
    frame_area = float(max(1, w * h))
    area_ratio = (bw * bh) / frame_area
    area_pct = area_ratio * 100.0

    # 1. Area factor (45%): nonlinear curve so 1% defect isn't negligible and >=15% nears 100
    area_score = min(100.0, (math.sqrt(max(0.0, area_ratio) / 0.16)) * 100.0)

    # 2. Perspective / lane-proximity factor (25%)
    cx = (x1 + x2) / 2.0 / max(1.0, w)
    y_bottom = y2 / max(1.0, h)
    # Closer to bottom = closer to vehicle tyres
    proximity = min(1.0, max(0.0, (y_bottom - 0.18) / 0.82))
    # Closer to horizontal center lane = higher vehicle impact risk
    lane_center_weight = 1.0 - min(1.0, abs(cx - 0.5) * 1.6)
    position_score = min(100.0, (proximity * 0.72 + lane_center_weight * 0.28) * 100.0)

    # 3. Local surface distress & cavity contrast (15%)
    roughness_score, depth_score = _compute_surface_distress(bgr, [x1, y1, x2, y2])
    surface_score = 0.5 * roughness_score + 0.5 * depth_score

    # 4. Damage class structural weight * confidence reliability (15%)
    damage_weight = float(meta.get("weight", 0.75))
    class_conf_score = min(100.0, (damage_weight * 0.75 + confidence * 0.25) * 100.0)

    raw_score = (
        0.45 * area_score
        + 0.25 * position_score
        + 0.15 * surface_score
        + 0.15 * class_conf_score
    )
    # Gently scale by damage type so a giant hairline crack doesn't outweigh a deep pothole
    scaled = raw_score * (0.68 + 0.32 * damage_weight)
    severity_score = round(min(100.0, max(5.0, scaled)), 1)
    tier = _severity_tier(severity_score)
    tier_info = SEVERITY_TIERS[tier]

    # Indicative municipal repair cost scaled by defect size
    base_low, base_high = meta.get("cost_range_usd", (60, 180))
    size_mult = 0.8 + min(2.4, area_pct / 3.5)
    est_low = int(round((base_low * size_mult) / 5.0) * 5)
    est_high = int(round((base_high * size_mult) / 5.0) * 5)

    return {
        "id": det_id,
        "code": meta["code"],
        "label": meta["label"],
        "description": meta["description"],
        "confidence": round(float(confidence), 4),
        "bbox": [x1, y1, x2, y2],
        "bbox_norm": [
            round(x1 / w, 4),
            round(y1 / h, 4),
            round(x2 / w, 4),
            round(y2 / h, 4),
        ],
        "width_px": bw,
        "height_px": bh,
        "area_pct": round(area_pct, 2),
        "severity_score": severity_score,
        "severity": tier,
        "color": tier_info["hex"],
        "priority": tier_info["priority"],
        "sla": tier_info["sla"],
        "repair_method": meta["repair_method"],
        "estimated_cost_usd": [est_low, max(est_low + 25, est_high)],
        "source_model": source_model,
        "factors": {
            "area_score": round(area_score, 1),
            "position_score": round(position_score, 1),
            "roughness_score": roughness_score,
            "depth_contrast_score": depth_score,
            "class_conf_score": round(class_conf_score, 1),
        },
    }


def _run_raw_inference(
    bgr: np.ndarray,
    model_key: str,
    conf: float,
    iou_nms: float = 0.45,
) -> list[dict[str, Any]]:
    """Run one model or ensemble fusion and return raw box dicts before severity scoring."""
    raw_preds: list[dict[str, Any]] = []
    keys = ["pothole", "rdd2022"] if model_key == "ensemble" else [model_key]

    for mk in keys:
        model = get_model(mk)
        # Use slightly larger imgsz for YOLO11n RDD2022 (trained at 800) if image is big
        imgsz = 640
        res = model.predict(
            source=bgr,
            conf=conf,
            iou=iou_nms,
            imgsz=imgsz,
            verbose=False,
        )[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            continue
        names = res.names or {}
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy()
        for box, c, cls_id in zip(xyxy, confs, clss):
            raw_name = names.get(int(cls_id), str(int(cls_id)))
            meta = _resolve_damage_meta(mk, raw_name)
            raw_preds.append(
                {
                    "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                    "confidence": float(c),
                    "meta": meta,
                    "source_model": MODEL_REGISTRY[mk]["architecture"],
                }
            )

    if model_key == "ensemble" and len(raw_preds) > 1:
        # Class-aware IoU fusion: keep highest confidence box for overlapping same-class detections
        raw_preds.sort(key=lambda d: d["confidence"], reverse=True)
        fused: list[dict[str, Any]] = []
        for pred in raw_preds:
            duplicate = False
            for kept in fused:
                if kept["meta"]["code"] == pred["meta"]["code"] and _iou(kept["bbox"], pred["bbox"]) > 0.45:
                    duplicate = True
                    break
            if not duplicate:
                fused.append(pred)
        return fused

    raw_preds.sort(key=lambda d: d["confidence"], reverse=True)
    return raw_preds


def compute_road_summary(detections: list[dict[str, Any]], img_w: int, img_h: int) -> dict[str, Any]:
    """Aggregate per-detection scores into a civic Road Condition Index (PCI-inspired)."""
    counts_by_severity = {"Critical": 0, "High": 0, "Moderate": 0, "Low": 0}
    counts_by_type: dict[str, int] = {}
    total_area_pct = 0.0
    cost_low = 0
    cost_high = 0
    penalty = 0.0
    max_score = 0.0
    max_tier = "None"

    tier_order = {"None": 0, "Low": 1, "Moderate": 2, "High": 3, "Critical": 4}
    for det in detections:
        sev = det["severity"]
        counts_by_severity[sev] = counts_by_severity.get(sev, 0) + 1
        counts_by_type[det["label"]] = counts_by_type.get(det["label"], 0) + 1
        total_area_pct += float(det.get("area_pct", 0.0))
        cost = det.get("estimated_cost_usd", [0, 0])
        cost_low += int(cost[0])
        cost_high += int(cost[1])
        penalty += SEVERITY_TIERS[sev]["pci_penalty"] * (0.7 + 0.3 * (det["severity_score"] / 100.0))
        if det["severity_score"] > max_score:
            max_score = det["severity_score"]
        if tier_order.get(sev, 0) > tier_order.get(max_tier, 0):
            max_tier = sev

    pci = round(max(0.0, min(100.0, 100.0 - penalty)), 1)
    if pci >= 85:
        grade, condition = "A", "Good"
    elif pci >= 70:
        grade, condition = "B", "Satisfactory"
    elif pci >= 55:
        grade, condition = "C", "Fair"
    elif pci >= 40:
        grade, condition = "D", "Poor"
    elif pci >= 25:
        grade, condition = "E", "Very Poor"
    else:
        grade, condition = "F", "Failed"

    if counts_by_severity["Critical"] > 0:
        action = "Dispatch emergency crew within 24 hours; place hazard cones or signage immediately."
    elif counts_by_severity["High"] > 0:
        action = "Schedule urgent asphalt patching within 72 hours to prevent rapid rim/tire damage."
    elif counts_by_severity["Moderate"] > 0:
        action = "Add to 14-day municipal maintenance cycle and monitor after rainfall."
    elif counts_by_severity["Low"] > 0:
        action = "Log for routine preventive sealing during the next quarterly road audit."
    else:
        action = "No road distress detected. Surface appears clear for normal traffic."

    return {
        "total_detections": len(detections),
        "counts_by_severity": counts_by_severity,
        "counts_by_type": counts_by_type,
        "max_severity": max_tier,
        "max_severity_score": round(max_score, 1),
        "avg_severity_score": round(
            sum(d["severity_score"] for d in detections) / len(detections), 1
        )
        if detections
        else 0.0,
        "total_affected_area_pct": round(min(100.0, total_area_pct), 2),
        "pci_score": pci,
        "grade": grade,
        "condition": condition,
        "priority_action": action,
        "estimated_cost_usd": [cost_low, cost_high],
        "image_width": img_w,
        "image_height": img_h,
    }


def _draw_corner_box(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    """Draw a sleek corner-bracketed bounding box for civic computer vision clarity."""
    cv2.rectangle(img, (x1, y1), (x2, y2), color, max(1, thickness - 1), cv2.LINE_AA)
    clen = max(10, min(28, int(min(x2 - x1, y2 - y1) * 0.24)))
    cthick = max(2, thickness + 1)
    # Top-left
    cv2.line(img, (x1, y1), (x1 + clen, y1), color, cthick, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + clen), color, cthick, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - clen, y1), color, cthick, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + clen), color, cthick, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + clen, y2), color, cthick, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - clen), color, cthick, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - clen, y2), color, cthick, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - clen), color, cthick, cv2.LINE_AA)


def annotate_image(
    bgr: np.ndarray,
    detections: list[dict[str, Any]],
    draw_labels: bool = True,
    show_heatmap: bool = False,
) -> np.ndarray:
    """Render annotated image with translucent fills, corner brackets, and severity badges."""
    canvas = bgr.copy()
    h, w = canvas.shape[:2]
    scale = max(0.45, min(1.05, min(w, h) / 760.0))
    thickness = max(2, int(round(scale * 2.6)))

    if show_heatmap and detections:
        heat = np.zeros((h, w), dtype=np.float32)
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            rx = max(12.0, (x2 - x1) * 0.65)
            ry = max(12.0, (y2 - y1) * 0.65)
            yy, xx = np.ogrid[max(0, int(cy - ry * 2)) : min(h, int(cy + ry * 2)), max(0, int(cx - rx * 2)) : min(w, int(cx + rx * 2))]
            g = np.exp(-(((xx - cx) ** 2) / (2 * rx * rx) + ((yy - cy) ** 2) / (2 * ry * ry)))
            weight = det["severity_score"] / 100.0
            ys = slice(max(0, int(cy - ry * 2)), min(h, int(cy + ry * 2)))
            xs = slice(max(0, int(cx - rx * 2)), min(w, int(cx + rx * 2)))
            heat[ys, xs] = np.maximum(heat[ys, xs], (g * weight).astype(np.float32))
        heat_u8 = np.clip(heat * 255.0, 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
        alpha = (heat * 0.58)[..., None]
        canvas = np.clip(canvas * (1.0 - alpha) + colored * alpha, 0, 255).astype(np.uint8)

    overlay = canvas.copy()
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        tier = det["severity"]
        color = SEVERITY_TIERS.get(tier, SEVERITY_TIERS["Moderate"])["bgr"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, 0.14 if not show_heatmap else 0.06, canvas, 0.86 if not show_heatmap else 0.94, 0, canvas)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.72, scale * 0.62))
    font_thick = max(1, int(round(font_scale * 2.2)))

    # First pass: draw all bounding boxes so labels always render cleanly on top
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        tier = det["severity"]
        color = SEVERITY_TIERS.get(tier, SEVERITY_TIERS["Moderate"])["bgr"]
        _draw_corner_box(canvas, x1, y1, x2, y2, color, thickness)

    if draw_labels:
        placed_labels: list[tuple[int, int, int, int]] = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            tier = det["severity"]
            color = SEVERITY_TIERS.get(tier, SEVERITY_TIERS["Moderate"])["bgr"]
            tag = f"#{det['id']} {det['label']}  {det['confidence']*100:.0f}%  {tier} ({det['severity_score']:.0f})"
            (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, font_thick)
            pad_x, pad_y = 7, 5
            pill_h = th + pad_y * 2
            pill_w = tw + pad_x * 2
            bx1 = max(2, min(w - pill_w - 2, x1))
            by1 = y1 - pill_h - 4 if y1 - pill_h - 4 >= 0 else min(h - pill_h - 2, y1 + 6)

            # Simple vertical nudge to prevent overlapping label pills
            for _ in range(8):
                bx2, by2 = bx1 + pill_w, by1 + pill_h
                overlap = any(
                    not (bx2 <= lx1 or bx1 >= lx2 or by2 <= ly1 or by1 >= ly2)
                    for lx1, ly1, lx2, ly2 in placed_labels
                )
                if not overlap:
                    break
                if by1 - (pill_h + 3) >= 2:
                    by1 -= pill_h + 3
                elif by2 + pill_h + 3 <= h - 2:
                    by1 += pill_h + 3
                else:
                    break

            bx2, by2 = bx1 + pill_w, by1 + pill_h
            placed_labels.append((bx1, by1, bx2, by2))
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (14, 18, 25), -1)
            cv2.rectangle(canvas, (bx1, by1), (bx1 + 4, by2), color, -1)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                tag,
                (bx1 + pad_x + 2, by2 - pad_y - baseline // 2),
                font,
                font_scale,
                (248, 250, 252),
                font_thick,
                cv2.LINE_AA,
            )

    return canvas


def detect_image(
    image_bgr: np.ndarray,
    filename: str,
    model_key: str = "ensemble",
    conf: float = 0.25,
    iou_nms: float = 0.45,
    save_files: bool = True,
) -> dict[str, Any]:
    """Run full YOLO detection + severity estimation + annotation on a single image."""
    if model_key not in MODEL_REGISTRY:
        model_key = "ensemble"
    t0 = time.perf_counter()
    h, w = image_bgr.shape[:2]

    raw_preds = _run_raw_inference(image_bgr, model_key, conf, iou_nms)
    detections: list[dict[str, Any]] = []
    for pred in raw_preds:
        det = compute_severity(
            box=[int(round(v)) for v in pred["bbox"]],
            frame_shape=image_bgr.shape,
            meta=pred["meta"],
            confidence=pred["confidence"],
            bgr=image_bgr,
            det_id=0,
            source_model=pred["source_model"],
        )
        detections.append(det)

    # Sort highest severity first so #1 is always the worst hazard
    detections.sort(key=lambda d: (d["severity_score"], d["confidence"]), reverse=True)
    for idx, det in enumerate(detections, start=1):
        det["id"] = idx

    inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    summary = compute_road_summary(detections, w, h)
    summary["inference_ms"] = inference_ms

    inspection_id = uuid.uuid4().hex[:12]
    orig_url = ann_url = heat_url = None
    if save_files:
        orig_name = f"{inspection_id}_orig.jpg"
        ann_name = f"{inspection_id}_annotated.jpg"
        heat_name = f"{inspection_id}_heatmap.jpg"

        cv2.imwrite(str(OUTPUTS_DIR / orig_name), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        annotated = annotate_image(image_bgr, detections, draw_labels=True, show_heatmap=False)
        cv2.imwrite(str(OUTPUTS_DIR / ann_name), annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
        heatmap = annotate_image(image_bgr, detections, draw_labels=True, show_heatmap=True)
        cv2.imwrite(str(OUTPUTS_DIR / heat_name), heatmap, [cv2.IMWRITE_JPEG_QUALITY, 92])

        orig_url = f"/outputs/{orig_name}"
        ann_url = f"/outputs/{ann_name}"
        heat_url = f"/outputs/{heat_name}"

    return {
        "id": inspection_id,
        "media_type": "image",
        "filename": filename,
        "model_key": model_key,
        "model_name": MODEL_REGISTRY[model_key]["name"],
        "architecture": MODEL_REGISTRY[model_key]["architecture"],
        "conf_threshold": conf,
        "inference_ms": inference_ms,
        "original_url": orig_url,
        "annotated_url": ann_url,
        "heatmap_url": heat_url,
        "detections": detections,
        "summary": summary,
    }


@dataclass
class _Track:
    track_id: int
    code: str
    label: str
    bbox: list[int]
    last_frame: int
    first_frame: int
    first_ts: float
    last_ts: float
    hits: int = 1
    peak_severity: float = 0.0
    peak_det: dict[str, Any] = field(default_factory=dict)
    peak_ts: float = 0.0
    peak_frame_idx: int = 0
    snapshot_url: str | None = None


class SimpleIoUTracker:
    """Zero-dependency multi-frame IoU tracker for video hazard deduplication."""

    def __init__(self, iou_threshold: float = 0.28, max_missed_frames: int = 18) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self.next_id = 1
        self.active: list[_Track] = []
        self.finished: list[_Track] = []

    def update(
        self,
        detections: list[dict[str, Any]],
        frame_idx: int,
        timestamp_sec: float,
        frame_bgr: np.ndarray,
    ) -> list[dict[str, Any]]:
        matched_tracks: set[int] = set()
        assigned_dets: list[dict[str, Any]] = []

        for det in detections:
            best_t: _Track | None = None
            best_score = 0.0
            for tr in self.active:
                if tr.track_id in matched_tracks:
                    continue
                if tr.code != det["code"]:
                    continue
                ov = _iou(tr.bbox, det["bbox"])
                if ov > self.iou_threshold and ov > best_score:
                    best_score = ov
                    best_t = tr
            if best_t is not None:
                best_t.bbox = det["bbox"]
                best_t.last_frame = frame_idx
                best_t.last_ts = timestamp_sec
                best_t.hits += 1
                matched_tracks.add(best_t.track_id)
                det = dict(det)
                det["id"] = best_t.track_id
                det["timestamp_sec"] = round(timestamp_sec, 2)
                if det["severity_score"] >= best_t.peak_severity:
                    best_t.peak_severity = det["severity_score"]
                    best_t.peak_det = det
                    best_t.peak_ts = timestamp_sec
                    best_t.peak_frame_idx = frame_idx
                    best_t._best_crop = frame_bgr.copy()  # type: ignore[attr-defined]
                assigned_dets.append(det)
            else:
                tid = self.next_id
                self.next_id += 1
                det = dict(det)
                det["id"] = tid
                det["timestamp_sec"] = round(timestamp_sec, 2)
                tr = _Track(
                    track_id=tid,
                    code=det["code"],
                    label=det["label"],
                    bbox=det["bbox"],
                    last_frame=frame_idx,
                    first_frame=frame_idx,
                    first_ts=timestamp_sec,
                    last_ts=timestamp_sec,
                    peak_severity=det["severity_score"],
                    peak_det=det,
                    peak_ts=timestamp_sec,
                    peak_frame_idx=frame_idx,
                )
                tr._best_crop = frame_bgr.copy()  # type: ignore[attr-defined]
                self.active.append(tr)
                matched_tracks.add(tid)
                assigned_dets.append(det)

        still_active: list[_Track] = []
        for tr in self.active:
            if frame_idx - tr.last_frame > self.max_missed_frames:
                self.finished.append(tr)
            else:
                still_active.append(tr)
        self.active = still_active
        return assigned_dets

    def all_tracks(self) -> list[_Track]:
        return self.finished + self.active


def _open_ffmpeg_writer(out_path: Path, width: int, height: int, fps: float) -> subprocess.Popen[bytes] | None:
    """Open an imageio-ffmpeg H.264 pipe so output MP4 plays natively in every browser."""
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "bgr24",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def detect_video(
    video_path: Path,
    filename: str,
    model_key: str = "pothole",
    conf: float = 0.25,
    frame_stride: int = 3,
    max_frames: int = 900,
    progress_cb: Callable[[float, str, int, int], None] | None = None,
) -> dict[str, Any]:
    """Process a road video with YOLO + IoU deduplication + H.264 browser output."""
    if model_key not in MODEL_REGISTRY:
        model_key = "pothole"
    frame_stride = max(1, min(15, int(frame_stride)))
    t0 = time.perf_counter()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {filename}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
    if fps <= 0 or math.isnan(fps) or fps > 120:
        fps = 24.0
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    total_to_process = min(reported_frames, max_frames) if reported_frames > 0 else max_frames

    # Keep dimensions even (required by yuv420p) and cap at 960px wide for crisp fast playback
    max_w = 960
    if orig_w > max_w:
        scale = max_w / orig_w
        out_w = int(orig_w * scale)
        out_h = int(orig_h * scale)
    else:
        out_w, out_h = orig_w, orig_h
    out_w = out_w - (out_w % 2)
    out_h = out_h - (out_h % 2)

    inspection_id = uuid.uuid4().hex[:12]
    out_mp4 = OUTPUTS_DIR / f"{inspection_id}_annotated.mp4"
    poster_path = OUTPUTS_DIR / f"{inspection_id}_poster.jpg"

    ffmpeg_proc = _open_ffmpeg_writer(out_mp4, out_w, out_h, fps)
    cv_writer = None
    out_ext = ".mp4"
    if ffmpeg_proc is None:
        out_ext = ".webm"
        out_mp4 = OUTPUTS_DIR / f"{inspection_id}_annotated.webm"
        cv_writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"VP80"), fps, (out_w, out_h))

    tracker = SimpleIoUTracker(iou_threshold=0.25, max_missed_frames=max(12, frame_stride * 6))
    last_dets: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []
    frames_read = 0
    frames_analyzed = 0
    poster_saved = False
    peak_frame_for_poster: np.ndarray | None = None
    peak_frame_score = -1.0

    try:
        while frames_read < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

            ts = frames_read / fps
            if frames_read % frame_stride == 0:
                raw_preds = _run_raw_inference(frame, model_key, conf)
                scored = [
                    compute_severity(
                        box=[int(round(v)) for v in p["bbox"]],
                        frame_shape=frame.shape,
                        meta=p["meta"],
                        confidence=p["confidence"],
                        bgr=frame,
                        det_id=0,
                        source_model=p["source_model"],
                    )
                    for p in raw_preds
                ]
                last_dets = tracker.update(scored, frames_read, ts, frame)
                frames_analyzed += 1

                if last_dets:
                    max_d = max(last_dets, key=lambda d: d["severity_score"])
                    timeline.append(
                        {
                            "t": round(ts, 2),
                            "count": len(last_dets),
                            "max_score": max_d["severity_score"],
                            "severity": max_d["severity"],
                        }
                    )
                    if max_d["severity_score"] > peak_frame_score:
                        peak_frame_score = max_d["severity_score"]
                        peak_frame_for_poster = annotate_image(frame, last_dets, draw_labels=True)

            annotated = annotate_image(frame, last_dets, draw_labels=True)
            # Subtle HUD bar on video frame
            hud = f"PotholeAI | t={ts:.1f}s | Frame Hazards: {len(last_dets)} | Unique Tracked: {len(tracker.all_tracks())}"
            cv2.rectangle(annotated, (0, 0), (out_w, 28), (11, 15, 20), -1)
            cv2.putText(annotated, hud, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (241, 245, 249), 1, cv2.LINE_AA)

            if not poster_saved and (frames_read == 0):
                cv2.imwrite(str(poster_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
                poster_saved = True

            if ffmpeg_proc is not None and ffmpeg_proc.stdin is not None:
                ffmpeg_proc.stdin.write(annotated.tobytes())
            elif cv_writer is not None:
                cv_writer.write(annotated)

            frames_read += 1
            if progress_cb and (frames_read % max(1, frame_stride * 2) == 0 or frames_read == 1):
                pct = min(96.0, (frames_read / max(1, total_to_process)) * 96.0)
                progress_cb(pct, f"Analyzing frame {frames_read}/{total_to_process}…", frames_read, total_to_process)
    finally:
        cap.release()
        if ffmpeg_proc is not None:
            if ffmpeg_proc.stdin is not None:
                ffmpeg_proc.stdin.close()
            ffmpeg_proc.wait(timeout=60)
        if cv_writer is not None:
            cv_writer.release()

    # Overwrite poster with the single highest-severity annotated frame
    if peak_frame_for_poster is not None:
        cv2.imwrite(str(poster_path), peak_frame_for_poster, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # Build deduplicated hazard tracks sorted by severity
    tracks_raw = tracker.all_tracks()
    # Keep tracks confirmed across >=2 sampled frames OR high-confidence single hits (e.g. short clip)
    min_hits = 2 if frames_analyzed >= 12 else 1
    valid_tracks = [t for t in tracks_raw if t.hits >= min_hits or t.peak_det.get("confidence", 0) >= 0.45]
    valid_tracks.sort(key=lambda t: t.peak_severity, reverse=True)

    tracks_out: list[dict[str, Any]] = []
    for rank, tr in enumerate(valid_tracks[:40], start=1):
        det = dict(tr.peak_det)
        det["id"] = rank
        det["track_id"] = tr.track_id
        det["hits"] = tr.hits
        det["first_seen_sec"] = round(tr.first_ts, 2)
        det["last_seen_sec"] = round(tr.last_ts, 2)
        det["peak_timestamp_sec"] = round(tr.peak_ts, 2)

        best_frame = getattr(tr, "_best_crop", None)
        if best_frame is not None and rank <= 12:
            snap_name = f"{inspection_id}_track_{rank}.jpg"
            snap_img = annotate_image(best_frame, [det], draw_labels=True)
            cv2.imwrite(str(OUTPUTS_DIR / snap_name), snap_img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            det["snapshot_url"] = f"/outputs/{snap_name}"
        tracks_out.append(det)

    # Free temporary frame buffers
    for tr in tracks_raw:
        if hasattr(tr, "_best_crop"):
            delattr(tr, "_best_crop")

    elapsed_sec = round(time.perf_counter() - t0, 2)
    duration_sec = round(frames_read / fps, 2) if fps else 0.0
    summary = compute_road_summary(tracks_out, out_w, out_h)
    summary["inference_ms"] = round(elapsed_sec * 1000.0, 1)
    summary["duration_sec"] = duration_sec
    summary["frames_total"] = frames_read
    summary["frames_analyzed"] = frames_analyzed
    summary["frame_stride"] = frame_stride
    summary["fps"] = round(fps, 1)
    summary["unique_hazards"] = len(tracks_out)

    if progress_cb:
        progress_cb(100.0, "Completed", frames_read, frames_read)

    return {
        "id": inspection_id,
        "media_type": "video",
        "filename": filename,
        "model_key": model_key,
        "model_name": MODEL_REGISTRY[model_key]["name"],
        "architecture": MODEL_REGISTRY[model_key]["architecture"],
        "conf_threshold": conf,
        "inference_ms": summary["inference_ms"],
        "duration_sec": duration_sec,
        "annotated_url": f"/outputs/{inspection_id}_annotated{out_ext}",
        "poster_url": f"/outputs/{inspection_id}_poster.jpg",
        "original_url": None,
        "heatmap_url": None,
        "detections": tracks_out,
        "tracks": tracks_out,
        "timeline": timeline,
        "summary": summary,
    }
