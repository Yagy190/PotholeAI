"""Lightweight SQLite persistence for inspections and civic 311 reports."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

from .config import DB_PATH, REPORT_STATUSES

_LOCK = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inspections (
                    id TEXT PRIMARY KEY,
                    ticket_id TEXT,
                    media_type TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    conf_threshold REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    detection_count INTEGER NOT NULL DEFAULT 0,
                    max_severity TEXT NOT NULL DEFAULT 'None',
                    max_severity_score REAL NOT NULL DEFAULT 0,
                    pci_score REAL NOT NULL DEFAULT 100,
                    grade TEXT NOT NULL DEFAULT 'A',
                    estimated_cost_low INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_high INTEGER NOT NULL DEFAULT 0,
                    original_url TEXT,
                    annotated_url TEXT,
                    heatmap_url TEXT,
                    location_text TEXT DEFAULT '',
                    latitude REAL,
                    longitude REAL,
                    notes TEXT DEFAULT '',
                    report_status TEXT NOT NULL DEFAULT 'Unreported',
                    result_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_inspections_created ON inspections(created_at DESC)"
            )
            conn.commit()
        finally:
            conn.close()


def _make_ticket_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%y%m%d")
    return f"RD-{stamp}-{uuid.uuid4().hex[:4].upper()}"


def save_inspection(record: dict[str, Any]) -> dict[str, Any]:
    inspection_id = record.get("id") or uuid.uuid4().hex[:12]
    created_at = record.get("created_at") or datetime.now(timezone.utc).isoformat()
    summary = record.get("summary", {})
    cost = summary.get("estimated_cost_usd", [0, 0])
    cost_low = int(cost[0]) if isinstance(cost, (list, tuple)) and len(cost) == 2 else 0
    cost_high = int(cost[1]) if isinstance(cost, (list, tuple)) and len(cost) == 2 else 0

    ticket_id = record.get("ticket_id") or _make_ticket_id()
    status = record.get("report_status") or (
        "Reported" if summary.get("total_detections", 0) > 0 and record.get("auto_report") else "Unreported"
    )

    payload = dict(record)
    payload["id"] = inspection_id
    payload["ticket_id"] = ticket_id
    payload["created_at"] = created_at
    payload["report_status"] = status

    with _LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO inspections (
                    id, ticket_id, media_type, filename, model_key, conf_threshold,
                    created_at, detection_count, max_severity, max_severity_score,
                    pci_score, grade, estimated_cost_low, estimated_cost_high,
                    original_url, annotated_url, heatmap_url,
                    location_text, latitude, longitude, notes, report_status, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inspection_id,
                    ticket_id,
                    payload.get("media_type", "image"),
                    payload.get("filename", "upload"),
                    payload.get("model_key", "pothole"),
                    float(payload.get("conf_threshold", 0.25)),
                    created_at,
                    int(summary.get("total_detections", 0)),
                    str(summary.get("max_severity", "None")),
                    float(summary.get("max_severity_score", 0.0)),
                    float(summary.get("pci_score", 100.0)),
                    str(summary.get("grade", "A")),
                    cost_low,
                    cost_high,
                    payload.get("original_url"),
                    payload.get("annotated_url"),
                    payload.get("heatmap_url"),
                    payload.get("location_text", ""),
                    payload.get("latitude"),
                    payload.get("longitude"),
                    payload.get("notes", ""),
                    status,
                    json.dumps(payload),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    return payload


def _row_to_summary(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "ticket_id": row["ticket_id"],
        "media_type": row["media_type"],
        "filename": row["filename"],
        "model_key": row["model_key"],
        "conf_threshold": row["conf_threshold"],
        "created_at": row["created_at"],
        "detection_count": row["detection_count"],
        "max_severity": row["max_severity"],
        "max_severity_score": row["max_severity_score"],
        "pci_score": row["pci_score"],
        "grade": row["grade"],
        "estimated_cost_usd": [row["estimated_cost_low"], row["estimated_cost_high"]],
        "original_url": row["original_url"],
        "annotated_url": row["annotated_url"],
        "heatmap_url": row["heatmap_url"],
        "location_text": row["location_text"] or "",
        "latitude": row["latitude"],
        "longitude": row["longitude"],
        "notes": row["notes"] or "",
        "report_status": row["report_status"],
    }


def list_inspections(
    limit: int = 100,
    severity: str | None = None,
    status: str | None = None,
    media_type: str | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if severity and severity != "All":
        clauses.append("max_severity = ?")
        params.append(severity)
    if status and status != "All":
        clauses.append("report_status = ?")
        params.append(status)
    if media_type and media_type != "All":
        clauses.append("media_type = ?")
        params.append(media_type)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))

    with _LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                f"SELECT * FROM inspections {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [_row_to_summary(r) for r in rows]
        finally:
            conn.close()


def get_inspection(inspection_id: str) -> dict[str, Any] | None:
    with _LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM inspections WHERE id = ?", (inspection_id,)
            ).fetchone()
            if not row:
                return None
            data = json.loads(row["result_json"])
            # Always mirror mutable civic fields from columns
            data.update(
                {
                    "ticket_id": row["ticket_id"],
                    "location_text": row["location_text"] or "",
                    "latitude": row["latitude"],
                    "longitude": row["longitude"],
                    "notes": row["notes"] or "",
                    "report_status": row["report_status"],
                }
            )
            return data
        finally:
            conn.close()


def update_civic_report(
    inspection_id: str,
    location_text: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    notes: str | None = None,
    report_status: str | None = None,
) -> dict[str, Any] | None:
    current = get_inspection(inspection_id)
    if not current:
        return None

    new_loc = current.get("location_text", "") if location_text is None else location_text.strip()[:240]
    new_lat = current.get("latitude") if latitude is None else latitude
    new_lon = current.get("longitude") if longitude is None else longitude
    new_notes = current.get("notes", "") if notes is None else notes.strip()[:2000]
    new_status = current.get("report_status", "Unreported")
    if report_status is not None and report_status in REPORT_STATUSES:
        new_status = report_status

    current["location_text"] = new_loc
    current["latitude"] = new_lat
    current["longitude"] = new_lon
    current["notes"] = new_notes
    current["report_status"] = new_status

    with _LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                UPDATE inspections
                SET location_text = ?, latitude = ?, longitude = ?, notes = ?,
                    report_status = ?, result_json = ?
                WHERE id = ?
                """,
                (new_loc, new_lat, new_lon, new_notes, new_status, json.dumps(current), inspection_id),
            )
            conn.commit()
        finally:
            conn.close()
    return current


def delete_inspection(inspection_id: str) -> bool:
    with _LOCK:
        conn = _connect()
        try:
            cur = conn.execute("DELETE FROM inspections WHERE id = ?", (inspection_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def get_dashboard_stats() -> dict[str, Any]:
    with _LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_inspections,
                    COALESCE(SUM(detection_count), 0) AS total_detections,
                    COALESCE(SUM(CASE WHEN max_severity = 'Critical' THEN 1 ELSE 0 END), 0) AS critical_inspections,
                    COALESCE(SUM(CASE WHEN report_status IN ('Reported','Verified','Dispatched') THEN 1 ELSE 0 END), 0) AS open_tickets,
                    COALESCE(AVG(pci_score), 100) AS avg_pci,
                    COALESCE(SUM(estimated_cost_low), 0) AS total_cost_low,
                    COALESCE(SUM(estimated_cost_high), 0) AS total_cost_high
                FROM inspections
                """
            ).fetchone()
            return {
                "total_inspections": int(row["total_inspections"]),
                "total_detections": int(row["total_detections"]),
                "critical_inspections": int(row["critical_inspections"]),
                "open_tickets": int(row["open_tickets"]),
                "avg_pci": round(float(row["avg_pci"]), 1),
                "estimated_backlog_usd": [int(row["total_cost_low"]), int(row["total_cost_high"])],
            }
        finally:
            conn.close()
