"""
Medical Image Visualization and Annotation Module
==================================================
Provides professional, high-contrast bounding box rendering, coordinate clipping,
multi-style overlays (HUD reticles, translucent lumen wash, surgical crosshairs),
ROI vessel cropping, spatial caliper millimeter scaling, waveform plotting,
and export serialization for ultrasound artery detections.
"""

import io
import json
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from PIL import Image, ImageColor, ImageDraw, ImageFont

from inference import DetectionResult

# Optional Plotly for waveform charts
try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


# Professional medical imaging color options
COLOR_PRESETS = {
    "Clinical Cyan": "#00E5FF",      # Maximum visibility across hyperechoic and hypoechoic tissue
    "Medical Teal": "#0EA5E9",      # Sleek modern clinical accent
    "Electric Lime": "#10B981",     # High-contrast green positive indicator
    "Amber Alert": "#F59E0B",       # High-visibility warm highlight
    "Surgical Rose": "#F43F5E",     # High-urgency arterial contrast
    "Vivid Violet": "#A855F7",      # Distinct non-interfering spectrum
}


def hex_to_rgb(hex_code: str) -> Tuple[int, int, int]:
    """Converts a hex color string to an (R, G, B) integer tuple."""
    hex_clean = hex_code.lstrip("#")
    if len(hex_clean) == 6:
        return tuple(int(hex_clean[i:i+2], 16) for i in (0, 2, 4))
    return (0, 229, 255)


def get_default_font(size: int = 14) -> ImageFont.ImageFont:
    """Returns a readable PIL ImageFont, falling back to default if TrueType is unavailable."""
    font_candidates = [
        "arial.ttf",
        "seguiui.ttf",
        "calibri.ttf",
        "Helvetica.ttf",
        "DejaVuSans.ttf",
    ]
    for font_name in font_candidates:
        try:
            return ImageFont.truetype(font_name, size)
        except (IOError, OSError):
            continue
    return ImageFont.load_default()


def annotate_image(
    original_image: Image.Image,
    result: DetectionResult,
    line_width: int = 3,
    color_hex: str = "#00E5FF",
    show_labels: bool = True,
    show_scores: bool = True,
    box_style: str = "Clinical HUD",
    fill_opacity: float = 0.15,
    show_calipers: bool = False,
    mm_per_pixel: Optional[float] = None,
) -> Image.Image:
    """
    Renders predicted artery bounding boxes onto a copy of the original resolution image.

    Args:
        original_image: PIL Image of the ultrasound strip.
        result: DetectionResult containing bounding boxes and confidence scores.
        line_width: Thickness of bounding box borders in pixels.
        color_hex: Primary stroke color for the bounding boxes.
        show_labels: Whether to render the class name badge.
        show_scores: Whether to include the confidence probability in the badge.
        box_style: Visualization HUD style ('Clinical HUD', 'Classic Solid', 'Surgical Target').
        fill_opacity: Opacity (0.0 to 0.4) for translucent vessel lumen tint.
        show_calipers: Whether to display pixel / mm dimension measurements below box.
        mm_per_pixel: Optional spatial scale factor to display true anatomical millimeters.

    Returns:
        New PIL Image annotated with detected artery regions.
    """
    annotated = original_image.convert("RGB").copy()
    if result.count == 0:
        return annotated

    w, h = annotated.size
    primary_rgb = hex_to_rgb(color_hex)
    dark_shadow_rgb = (10, 15, 25)

    # Optional translucent lumen fill overlay
    if fill_opacity > 0.01:
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        alpha_val = int(max(0.0, min(0.6, fill_opacity)) * 255)
        for box in result.boxes:
            bx1 = max(0.0, min(float(w), box[0]))
            by1 = max(0.0, min(float(h), box[1]))
            bx2 = max(0.0, min(float(w), box[2]))
            by2 = max(0.0, min(float(h), box[3]))
            if bx2 > bx1 and by2 > by1:
                overlay_draw.rectangle([bx1, by1, bx2, by2], fill=(*primary_rgb, alpha_val))
        annotated = Image.alpha_composite(annotated.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(annotated)

    # Font sizing proportional to image resolution
    font_size = max(11, min(24, int(max(w, h) * 0.022)))
    font = get_default_font(font_size)
    caliper_font = get_default_font(max(9, font_size - 3))

    for i, (box, score, class_name) in enumerate(zip(result.boxes, result.scores, result.class_names)):
        x1 = max(0.0, min(float(w), box[0]))
        y1 = max(0.0, min(float(h), box[1]))
        x2 = max(0.0, min(float(w), box[2]))
        y2 = max(0.0, min(float(h), box[3]))

        if x2 <= x1 or y2 <= y1:
            continue

        bw = x2 - x1
        bh = y2 - y1

        # Base contrast shadow and bounding box
        shadow_width = line_width + 2
        draw.rectangle([x1 - 1, y1 - 1, x2 + 1, y2 + 1], outline=dark_shadow_rgb, width=shadow_width)
        draw.rectangle([x1, y1, x2, y2], outline=primary_rgb, width=line_width)

        # Style-specific reticles
        if box_style == "Clinical HUD":
            bracket_len = max(6.0, min(20.0, min(bw, bh) * 0.28))
            b_width = line_width + 2
            # Top-Left
            draw.line([(x1, y1), (x1 + bracket_len, y1)], fill=primary_rgb, width=b_width)
            draw.line([(x1, y1), (x1, y1 + bracket_len)], fill=primary_rgb, width=b_width)
            # Top-Right
            draw.line([(x2, y1), (x2 - bracket_len, y1)], fill=primary_rgb, width=b_width)
            draw.line([(x2, y1), (x2 - bracket_len, y1)], fill=primary_rgb, width=b_width)
            # Bottom-Left
            draw.line([(x1, y2), (x1 + bracket_len, y2)], fill=primary_rgb, width=b_width)
            draw.line([(x1, y2), (x1, y2 - bracket_len)], fill=primary_rgb, width=b_width)
            # Bottom-Right
            draw.line([(x2, y2), (x2 - bracket_len, y2)], fill=primary_rgb, width=b_width)
            draw.line([(x2, y2), (x2, y2 - bracket_len)], fill=primary_rgb, width=b_width)

        elif box_style == "Surgical Target":
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            ch_len = max(4.0, min(12.0, min(bw, bh) * 0.18))
            draw.line([(cx - ch_len, cy), (cx + ch_len, cy)], fill=(255, 255, 255), width=2)
            draw.line([(cx, cy - ch_len), (cx, cy + ch_len)], fill=(255, 255, 255), width=2)
            draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=primary_rgb)

        # Badge text
        label_parts = []
        if show_labels:
            label_parts.append(class_name)
        if show_scores:
            label_parts.append(f"{score:.2f}")
        badge_text = " ".join(label_parts) if label_parts else f"#{i+1}"

        try:
            bbox = font.getbbox(badge_text)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
        except AttributeError:
            text_w, text_h = draw.textsize(badge_text, font=font)

        padding_x = 7
        padding_y = 3
        badge_w = text_w + padding_x * 2
        badge_h = text_h + padding_y * 2

        badge_y1 = y1 - badge_h if y1 >= badge_h else y1
        badge_y2 = badge_y1 + badge_h
        badge_x1 = x1
        badge_x2 = min(float(w), x1 + badge_w)

        # High-contrast filled badge
        draw.rectangle([badge_x1, badge_y1, badge_x2, badge_y2], fill=primary_rgb)
        draw.rectangle([badge_x1, badge_y1, badge_x2, badge_y2], outline=dark_shadow_rgb, width=1)
        draw.text((badge_x1 + padding_x, badge_y1 + padding_y - 1), badge_text, fill=(10, 20, 35), font=font)

        # Optional caliper measurements below the box
        if show_calipers:
            if mm_per_pixel and mm_per_pixel > 0:
                bw_mm = bw * mm_per_pixel
                bh_mm = bh * mm_per_pixel
                caliper_text = f"{bw:.0f}×{bh:.0f} px ({bw_mm:.1f}×{bh_mm:.1f} mm)"
            else:
                caliper_text = f"{bw:.0f} × {bh:.0f} px"

            try:
                c_bbox = caliper_font.getbbox(caliper_text)
                cw = c_bbox[2] - c_bbox[0]
                ch = c_bbox[3] - c_bbox[1]
            except AttributeError:
                cw, ch = draw.textsize(caliper_text, font=caliper_font)

            c_y1 = y2 + 2 if (y2 + ch + 6) <= h else y2 - ch - 4
            draw.rectangle([x1, c_y1, x1 + cw + 8, c_y1 + ch + 4], fill=(15, 23, 42))
            draw.text((x1 + 4, c_y1 + 1), caliper_text, fill=(241, 245, 249), font=caliper_font)

    return annotated


def crop_detections(
    original_image: Image.Image,
    result: DetectionResult,
    padding: int = 14,
    mm_per_pixel: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Extracts individual cropped vessel patches with padding for high-magnification ROI inspection.
    """
    crops = []
    w, h = original_image.size
    for i, (box, score, class_name) in enumerate(zip(result.boxes, result.scores, result.class_names), start=1):
        x1, y1, x2, y2 = box
        cx1 = max(0, int(x1 - padding))
        cy1 = max(0, int(y1 - padding))
        cx2 = min(w, int(x2 + padding))
        cy2 = min(h, int(y2 + padding))

        cropped_img = original_image.crop((cx1, cy1, cx2, cy2))
        bw = round(x2 - x1, 1)
        bh = round(y2 - y1, 1)
        area = round(bw * bh, 1)
        aspect = round(bw / max(1.0, bh), 2)
        morphology = "Circular / Transverse" if 0.75 <= aspect <= 1.35 else "Elongated / Longitudinal"

        crop_dict = {
            "index": i,
            "image": cropped_img,
            "score": score,
            "class_name": class_name,
            "width": bw,
            "height": bh,
            "area": area,
            "aspect_ratio": aspect,
            "morphology": morphology,
            "crop_bbox": (cx1, cy1, cx2, cy2),
            "orig_bbox": (round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)),
        }

        if mm_per_pixel and mm_per_pixel > 0:
            crop_dict["width_mm"] = round(bw * mm_per_pixel, 2)
            crop_dict["height_mm"] = round(bh * mm_per_pixel, 2)
            crop_dict["area_mm2"] = round(area * (mm_per_pixel ** 2), 2)
            crop_dict["diameter_mm"] = round((crop_dict["width_mm"] + crop_dict["height_mm"]) / 2.0, 2)

        crops.append(crop_dict)
    return crops


def to_png_bytes(image: Image.Image) -> bytes:
    """Encodes a PIL Image into PNG bytes for in-memory HTTP download."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", quality=95, optimize=True)
    return buffer.getvalue()


def to_dataframe(result: DetectionResult, mm_per_pixel: Optional[float] = None) -> pd.DataFrame:
    """
    Transforms detection results into a clean tabular pandas DataFrame with clinical metrics.
    """
    cols = [
        "Index", "Class", "Confidence", "x_min (px)", "y_min (px)",
        "x_max (px)", "y_max (px)", "Width (px)", "Height (px)",
        "Area (px²)", "Aspect Ratio", "Morphology"
    ]
    if mm_per_pixel and mm_per_pixel > 0:
        cols.extend(["Width (mm)", "Height (mm)", "Lumen Area (mm²)", "Diameter (mm)"])

    if result.count == 0:
        return pd.DataFrame(columns=cols)

    records = []
    for i, (box, score, class_name) in enumerate(zip(result.boxes, result.scores, result.class_names), start=1):
        x1, y1, x2, y2 = box
        bw = round(x2 - x1, 2)
        bh = round(y2 - y1, 2)
        area = round(bw * bh, 2)
        aspect = round(bw / max(0.1, bh), 2)
        morphology = "Transverse / Oval" if 0.70 <= aspect <= 1.40 else "Longitudinal / Elongated"
        row = {
            "Index": i,
            "Class": class_name,
            "Confidence": round(score, 4),
            "x_min (px)": x1,
            "y_min (px)": y1,
            "x_max (px)": x2,
            "y_max (px)": y2,
            "Width (px)": bw,
            "Height (px)": bh,
            "Area (px²)": area,
            "Aspect Ratio": aspect,
            "Morphology": morphology,
        }
        if mm_per_pixel and mm_per_pixel > 0:
            w_mm = round(bw * mm_per_pixel, 2)
            h_mm = round(bh * mm_per_pixel, 2)
            row["Width (mm)"] = w_mm
            row["Height (mm)"] = h_mm
            row["Lumen Area (mm²)"] = round(area * (mm_per_pixel ** 2), 2)
            row["Diameter (mm)"] = round((w_mm + h_mm) / 2.0, 2)
        records.append(row)
    return pd.DataFrame(records)


def to_json_str(result: DetectionResult, mm_per_pixel: Optional[float] = None) -> str:
    """Serializes detection results into formatted JSON for PACS/research pipelines."""
    data = {
        "metadata": {
            "model": "D-FINE Nano",
            "backbone": "HGNetv2-B0",
            "device": result.device_used,
            "latency_ms": result.latency_ms,
            "image_size": {
                "width": result.image_size[0],
                "height": result.image_size[1]
            },
            "threshold": result.threshold_applied,
            "detections_count": result.count,
            "spatial_scale_mm_per_px": mm_per_pixel if (mm_per_pixel and mm_per_pixel > 0) else None,
        },
        "detections": []
    }

    for i, (box, score, label, class_name) in enumerate(
        zip(result.boxes, result.scores, result.labels, result.class_names)
    ):
        bw = round(box[2] - box[0], 2)
        bh = round(box[3] - box[1], 2)
        area = round(bw * bh, 2)
        aspect = round(bw / max(0.1, bh), 2)
        item = {
            "index": i + 1,
            "class_name": class_name,
            "label_id": label,
            "confidence": score,
            "bbox_xyxy": box,
            "width_px": bw,
            "height_px": bh,
            "area_px2": area,
            "aspect_ratio": aspect,
        }
        if mm_per_pixel and mm_per_pixel > 0:
            item["calibrated_mm"] = {
                "width_mm": round(bw * mm_per_pixel, 2),
                "height_mm": round(bh * mm_per_pixel, 2),
                "diameter_mm": round(((bw + bh) / 2.0) * mm_per_pixel, 2),
                "area_mm2": round(area * (mm_per_pixel ** 2), 2),
            }
        data["detections"].append(item)

    return json.dumps(data, indent=2)


def plot_pulsatility_waveform(
    temporal_df: pd.DataFrame,
    hemodynamics: Optional[Dict[str, float]] = None,
) -> Optional[Any]:
    """
    Renders an interactive Plotly waveform of arterial lumen diameter dynamics across time.
    """
    if not HAS_PLOTLY or temporal_df.empty or "Time (s)" not in temporal_df.columns:
        return None

    valid = temporal_df[temporal_df["Detected"] == True].copy()
    if valid.empty:
        return None

    fig = go.Figure()

    # Dynamic lumen diameter waveform
    fig.add_trace(go.Scatter(
        x=valid["Time (s)"],
        y=valid["Lumen Diameter (mm)"],
        mode="lines+markers",
        name="Lumen Diameter (mm)",
        line=dict(color="#0284C7", width=3, shape="spline"),
        marker=dict(size=6, color="#0369A1"),
    ))

    # Add systolic and diastolic reference bands
    if hemodynamics and hemodynamics.get("d_sys_mm", 0) > 0:
        d_sys = hemodynamics["d_sys_mm"]
        d_dia = hemodynamics["d_dia_mm"]
        fig.add_hline(
            y=d_sys,
            line_dash="dot",
            line_color="#10B981",
            annotation_text=f"Peak Systole ({d_sys:.2f} mm)",
            annotation_position="top right",
        )
        fig.add_hline(
            y=d_dia,
            line_dash="dot",
            line_color="#F59E0B",
            annotation_text=f"End Diastole ({d_dia:.2f} mm)",
            annotation_position="bottom right",
        )

    fig.update_layout(
        title="Arterial Pulsatility & Dynamic Lumen Caliber Waveform",
        xaxis_title="Time (seconds)",
        yaxis_title="Lumen Caliber (mm)",
        height=320,
        margin=dict(l=30, r=30, t=40, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#E2E8F0"),
        yaxis=dict(gridcolor="#E2E8F0"),
    )
    return fig


def generate_clinical_html_report(
    image_name: str,
    image_size: Tuple[int, int],
    result: DetectionResult,
    checkpoint_name: str,
    mm_per_pixel: Optional[float] = None,
) -> str:
    """
    Generates a sleek, printable medical diagnostic report in HTML format.
    """
    status_color = "#16A34A" if result.count > 0 else "#DC2626"
    status_text = f"{result.count} Artery Structure(s) Localized" if result.count > 0 else "No Arteries Identified"

    rows_html = ""
    for i, (box, score) in enumerate(zip(result.boxes, result.scores), start=1):
        bw = box[2] - box[0]
        bh = box[3] - box[1]
        area = bw * bh
        aspect = bw / max(0.1, bh)

        cal_str = ""
        if mm_per_pixel and mm_per_pixel > 0:
            bw_mm = bw * mm_per_pixel
            bh_mm = bh * mm_per_pixel
            area_mm2 = area * (mm_per_pixel ** 2)
            cal_str = f"<br/><small style='color: #0284C7;'>{bw_mm:.1f} × {bh_mm:.1f} mm ({area_mm2:.1f} mm²)</small>"

        rows_html += f"""
        <tr>
            <td style="padding: 8px 12px; border-bottom: 1px solid #E2E8F0;">#{i}</td>
            <td style="padding: 8px 12px; border-bottom: 1px solid #E2E8F0; font-weight: 600; color: #0284C7;">{score*100:.1f}%</td>
            <td style="padding: 8px 12px; border-bottom: 1px solid #E2E8F0;">[{box[0]:.1f}, {box[1]:.1f}, {box[2]:.1f}, {box[3]:.1f}]</td>
            <td style="padding: 8px 12px; border-bottom: 1px solid #E2E8F0;">{bw:.1f} × {bh:.1f} px{cal_str}</td>
            <td style="padding: 8px 12px; border-bottom: 1px solid #E2E8F0;">{area:.0f} px²</td>
            <td style="padding: 8px 12px; border-bottom: 1px solid #E2E8F0;">{aspect:.2f}</td>
        </tr>
        """

    scale_text = f"{mm_per_pixel:.4f} mm/pixel" if (mm_per_pixel and mm_per_pixel > 0) else "Uncalibrated (Pixels Only)"

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Vascular AI Clinical Report - {image_name}</title>
<style>
    body {{
        font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
        color: #1E293B;
        background: #F8FAFC;
        margin: 0;
        padding: 30px;
    }}
    .report-card {{
        max-width: 850px;
        margin: 0 auto;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        padding: 32px;
    }}
    .header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 2px solid #0EA5E9;
        padding-bottom: 16px;
        margin-bottom: 24px;
    }}
    .title {{
        font-size: 24px;
        font-weight: 700;
        color: #0F172A;
    }}
    .meta-grid {{
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 12px;
        margin-bottom: 24px;
        background: #F1F5F9;
        padding: 16px;
        border-radius: 8px;
        font-size: 14px;
    }}
    .badge {{
        display: inline-block;
        padding: 4px 12px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 13px;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        margin-top: 16px;
        font-size: 14px;
    }}
    th {{
        background: #F8FAFC;
        text-align: left;
        padding: 10px 12px;
        border-bottom: 2px solid #CBD5E1;
        font-weight: 600;
        color: #475569;
    }}
    .disclaimer {{
        margin-top: 30px;
        padding: 12px 16px;
        background: #FFFBEB;
        border-left: 4px solid #F59E0B;
        font-size: 12px;
        color: #78350F;
        border-radius: 0 6px 6px 0;
    }}
</style>
</head>
<body>
<div class="report-card">
    <div class="header">
        <div>
            <div class="title">🩺 Ultrasound Vascular Localization Report</div>
            <div style="font-size: 13px; color: #64748B; margin-top: 4px;">Powered by D-FINE Nano HGNetv2-B0 Deep Learning Model</div>
        </div>
        <div>
            <span class="badge" style="background: #E0F2FE; color: #0369A1;">CONFIDENTIAL MEDICAL AI</span>
        </div>
    </div>

    <div class="meta-grid">
        <div><strong>Source Frame:</strong> {image_name}</div>
        <div><strong>Image Resolution:</strong> {image_size[0]} × {image_size[1]} px</div>
        <div><strong>Spatial Calibration:</strong> {scale_text}</div>
        <div><strong>Model Checkpoint:</strong> {checkpoint_name}</div>
        <div><strong>Inference Latency:</strong> {result.latency_ms:.1f} ms ({result.device_used.upper()})</div>
        <div><strong>Confidence Threshold:</strong> {result.threshold_applied * 100:.0f}%</div>
        <div><strong>Diagnostic Status:</strong> <span style="color: {status_color}; font-weight: 600;">{status_text}</span></div>
    </div>

    <h3 style="margin-top: 24px; font-size: 17px; color: #0F172A;">Quantitative Detection Summary</h3>
    <table>
        <thead>
            <tr>
                <th>Vessel #</th>
                <th>Confidence</th>
                <th>Bounding Coordinates [x1, y1, x2, y2]</th>
                <th>Dimensions</th>
                <th>Lumen Area</th>
                <th>Aspect Ratio</th>
            </tr>
        </thead>
        <tbody>
            {rows_html if rows_html else '<tr><td colspan="6" style="padding: 16px; text-align: center; color: #94A3B8;">No arterial structures detected above threshold</td></tr>'}
        </tbody>
    </table>

    <div class="disclaimer">
        <strong>⚠️ Prototype Notice:</strong> Model predictions for research and verification purposes only. Not intended for direct diagnostic decisions or surgical navigation without qualified clinician validation.
    </div>
</div>
</body>
</html>
"""
    return html
