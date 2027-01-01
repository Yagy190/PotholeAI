"""Export civic inspection reports as PDF (ReportLab), CSV, or JSON."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .config import OUTPUTS_DIR, SEVERITY_TIERS


def _hex_to_rl(hex_str: str) -> colors.Color:
    return colors.HexColor(hex_str)


def export_json_bytes(inspection: dict[str, Any]) -> bytes:
    return json.dumps(inspection, indent=2).encode("utf-8")


def export_csv_bytes(inspection: dict[str, Any]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "ticket_id",
            "inspection_id",
            "media_type",
            "filename",
            "location",
            "latitude",
            "longitude",
            "report_status",
            "detection_id",
            "damage_code",
            "damage_label",
            "confidence",
            "severity_score",
            "severity_tier",
            "priority",
            "sla",
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
            "area_pct",
            "est_cost_low_usd",
            "est_cost_high_usd",
            "repair_method",
            "timestamp_sec",
        ]
    )
    items = inspection.get("detections") or inspection.get("tracks") or []
    for det in items:
        bbox = det.get("bbox") or [0, 0, 0, 0]
        cost = det.get("estimated_cost_usd") or [0, 0]
        writer.writerow(
            [
                inspection.get("ticket_id", ""),
                inspection.get("id", ""),
                inspection.get("media_type", ""),
                inspection.get("filename", ""),
                inspection.get("location_text", ""),
                inspection.get("latitude", ""),
                inspection.get("longitude", ""),
                inspection.get("report_status", ""),
                det.get("id", ""),
                det.get("code", ""),
                det.get("label", ""),
                f"{float(det.get('confidence', 0)):.3f}",
                f"{float(det.get('severity_score', 0)):.1f}",
                det.get("severity", ""),
                det.get("priority", ""),
                det.get("sla", ""),
                bbox[0],
                bbox[1],
                bbox[2],
                bbox[3],
                f"{float(det.get('area_pct', 0)):.2f}",
                cost[0] if len(cost) == 2 else 0,
                cost[1] if len(cost) == 2 else 0,
                det.get("repair_method", ""),
                det.get("peak_timestamp_sec", det.get("timestamp_sec", "")),
            ]
        )
    return buf.getvalue().encode("utf-8")


def _resolve_output_image(inspection: dict[str, Any]) -> Path | None:
    url = inspection.get("annotated_url") or ""
    if url.startswith("/outputs/"):
        p = OUTPUTS_DIR / url.replace("/outputs/", "", 1)
        if p.exists() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            return p
    # For videos, fall back to the highest-severity track snapshot if available
    tracks = inspection.get("tracks") or []
    for tr in tracks:
        snap = tr.get("snapshot_url") or ""
        if snap.startswith("/outputs/"):
            p = OUTPUTS_DIR / snap.replace("/outputs/", "", 1)
            if p.exists():
                return p
    return None


def export_pdf_bytes(inspection: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
        title=f"PotholeAI Civic Report {inspection.get('ticket_id', '')}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleWhite", parent=styles["Heading1"], textColor=colors.white, fontSize=18, leading=22, spaceAfter=2
    )
    sub_style = ParagraphStyle(
        "SubLight", parent=styles["Normal"], textColor=colors.HexColor("#cbd5e1"), fontSize=9, leading=12
    )
    h2_style = ParagraphStyle(
        "H2Dark", parent=styles["Heading2"], textColor=colors.HexColor("#0f172a"), fontSize=12, spaceBefore=12, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "BodyDark", parent=styles["Normal"], textColor=colors.HexColor("#334155"), fontSize=9, leading=13
    )
    cell_style = ParagraphStyle(
        "Cell", parent=styles["Normal"], textColor=colors.HexColor("#1e293b"), fontSize=8, leading=10
    )

    story: list[Any] = []

    # Header banner
    banner_data = [
        [
            Paragraph("PotholeAI · Road Damage Inspection Report", title_style),
            Paragraph(
                f"<b>Ticket:</b> {inspection.get('ticket_id', 'N/A')}<br/>"
                f"<b>Status:</b> {inspection.get('report_status', 'Unreported')}<br/>"
                f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                ParagraphStyle("BannerRight", parent=sub_style, alignment=2),
            ),
        ],
        [
            Paragraph(
                f"Civic Surface Distress Assessment  |  Model: {inspection.get('model_name', inspection.get('model_key', 'YOLO'))}  |  "
                f"Media: {inspection.get('filename', 'N/A')} ({inspection.get('media_type', 'image').upper()})",
                sub_style,
            ),
            "",
        ],
    ]
    banner = Table(banner_data, colWidths=[4.9 * inch, 2.5 * inch])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0b0f14")),
                ("SPAN", (0, 1), (1, 1)),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, 0), 12),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LINEBELOW", (0, 1), (-1, 1), 3, colors.HexColor("#f59e0b")),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 12))

    # Executive KPIs
    summary = inspection.get("summary", {})
    cost = summary.get("estimated_cost_usd", [0, 0])
    cost_str = f"${cost[0]:,} – ${cost[1]:,}" if cost[1] > 0 else "$0"
    max_sev = summary.get("max_severity", "None")
    sev_hex = SEVERITY_TIERS.get(max_sev, {}).get("hex", "#22c55e")

    kpi_data = [
        [
            "TOTAL DEFECTS",
            "MAX SEVERITY",
            "ROAD PCI SCORE",
            "EST. REPAIR BUDGET",
        ],
        [
            str(summary.get("total_detections", 0)),
            f"{max_sev} ({summary.get('max_severity_score', 0):.0f}/100)",
            f"{summary.get('pci_score', 100):.0f}/100 (Grade {summary.get('grade', 'A')})",
            cost_str,
        ],
    ]
    kpi_table = Table(kpi_data, colWidths=[1.75 * inch, 1.9 * inch, 1.95 * inch, 1.8 * inch])
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#cbd5e1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 7.5),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#64748b")),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 12),
                ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (1, 1), (1, 1), _hex_to_rl(sev_hex)),
                ("TOPPADDING", (0, 0), (-1, 0), 7),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ]
        )
    )
    story.append(kpi_table)
    story.append(Spacer(1, 10))

    # Location & Civic Notes
    loc = inspection.get("location_text") or "Not specified"
    lat, lon = inspection.get("latitude"), inspection.get("longitude")
    coords = f"{lat:.5f}, {lon:.5f}" if lat is not None and lon is not None else "Not pinned"
    notes = inspection.get("notes") or "No additional inspector notes."
    story.append(
        Paragraph(
            f"<b>Location:</b> {loc} &nbsp;&nbsp;|&nbsp;&nbsp; <b>GPS:</b> {coords}<br/>"
            f"<b>Recommended Dispatch Action:</b> {summary.get('priority_action', 'Routine monitoring')}<br/>"
            f"<b>Notes:</b> {notes}",
            body_style,
        )
    )

    # Embedded annotated image
    img_path = _resolve_output_image(inspection)
    if img_path is not None:
        story.append(Paragraph("Annotated Visual Evidence", h2_style))
        try:
            rl_img = RLImage(str(img_path))
            max_w = 7.3 * inch
            max_h = 3.55 * inch
            scale = min(max_w / rl_img.imageWidth, max_h / rl_img.imageHeight, 1.0)
            rl_img.drawWidth = rl_img.imageWidth * scale
            rl_img.drawHeight = rl_img.imageHeight * scale
            rl_img.hAlign = "CENTER"
            story.append(rl_img)
            story.append(Spacer(1, 8))
        except Exception:
            story.append(Paragraph("(Image preview unavailable.)", body_style))

    # Prioritized defect table
    items = inspection.get("detections") or inspection.get("tracks") or []
    story.append(Paragraph(f"Detected Road Defects ({len(items)})", h2_style))
    if not items:
        story.append(Paragraph("No potholes or road surface defects detected above the configured confidence threshold.", body_style))
    else:
        rows: list[list[Any]] = [
            ["#", "Damage Type", "Conf.", "Severity", "Area", "Priority / SLA", "Est. Cost", "Recommended Repair"]
        ]
        style_cmds: list[Any] = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 7.5),
            ("ALIGN", (0, 0), (5, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]
        for idx, det in enumerate(items[:40], start=1):
            sev = det.get("severity", "Low")
            sc = det.get("severity_score", 0)
            cost_item = det.get("estimated_cost_usd", [0, 0])
            style_cmds.append(
                ("TEXTCOLOR", (3, idx), (3, idx), _hex_to_rl(SEVERITY_TIERS.get(sev, {}).get("hex", "#334155")))
            )
            style_cmds.append(("FONTNAME", (3, idx), (3, idx), "Helvetica-Bold"))
            rows.append(
                [
                    Paragraph(str(det.get("id", idx)), cell_style),
                    Paragraph(f"{det.get('label', 'Pothole')}<br/><font color='#64748b'>{det.get('code', '')}</font>", cell_style),
                    Paragraph(f"{float(det.get('confidence', 0)) * 100:.0f}%", cell_style),
                    Paragraph(f"{sev}<br/>({sc:.0f}/100)", cell_style),
                    Paragraph(f"{float(det.get('area_pct', 0)):.1f}%", cell_style),
                    Paragraph(f"{det.get('priority', '')}<br/><font color='#64748b'>{det.get('sla', '')}</font>", cell_style),
                    Paragraph(f"${cost_item[0]}-${cost_item[1]}", cell_style),
                    Paragraph(det.get("repair_method", ""), cell_style),
                ]
            )
        det_table = Table(
            rows,
            colWidths=[0.35 * inch, 1.15 * inch, 0.48 * inch, 0.8 * inch, 0.48 * inch, 0.95 * inch, 0.72 * inch, 2.47 * inch],
            repeatRows=1,
        )
        det_table.setStyle(TableStyle(style_cmds))
        story.append(det_table)

    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#cbd5e1")))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<b>Severity Methodology:</b> Composite 0–100 score combining normalized bounding-box area (45%), "
            "perspective lane-proximity weight (25%), local texture roughness & shadow/cavity depth contrast (15%), "
            "and structural damage class weight adjusted by YOLO confidence (15%). Cost estimates are indicative "
            "municipal planning ranges for triage prioritization and should be verified on site by road crews.",
            ParagraphStyle("Footnote", parent=body_style, fontSize=7.5, textColor=colors.HexColor("#64748b"), leading=10),
        )
    )

    doc.build(story)
    return buf.getvalue()
