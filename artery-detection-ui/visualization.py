"""
Medical Image Visualization and Annotation Module
==================================================
Provides professional, high-contrast bounding box rendering, coordinate clipping,
and export serialization for ultrasound artery detections.
"""

import io
import json
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from PIL import Image, ImageColor, ImageDraw, ImageFont

from inference import DetectionResult


# Professional medical imaging color options
COLOR_PRESETS = {
    "Clinical Cyan": "#00E5FF",      # Maximum visibility across hyperechoic and hypoechoic tissue
    "Medical Teal": "#0EA5E9",      # Sleek modern clinical accent
    "Warning Amber": "#F59E0B",     # High-contrast warm highlight
    "Emerald Green": "#10B981",     # Standard positive detection
    "Signal Coral": "#F43F5E",      # High-urgency alert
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

    Returns:
        New PIL Image annotated with detected artery regions.
    """
    # Create an RGB copy preserving the original resolution and aspect ratio
    annotated = original_image.convert("RGB").copy()
    if result.count == 0:
        return annotated

    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    primary_rgb = hex_to_rgb(color_hex)
    dark_shadow_rgb = (10, 15, 25)  # Dark contrast underlay

    # Font sizing proportional to image resolution
    font_size = max(11, min(24, int(max(w, h) * 0.022)))
    font = get_default_font(font_size)

    for i, (box, score, class_name) in enumerate(zip(result.boxes, result.scores, result.class_names)):
        # Clip bounding box coordinates to image boundaries
        x1 = max(0.0, min(float(w), box[0]))
        y1 = max(0.0, min(float(h), box[1]))
        x2 = max(0.0, min(float(w), box[2]))
        y2 = max(0.0, min(float(h), box[3]))

        if x2 <= x1 or y2 <= y1:
            continue

        # Draw a 1px dark shadow outline first to ensure contrast on bright ultrasound speckle
        shadow_width = line_width + 2
        draw.rectangle([x1 - 1, y1 - 1, x2 + 1, y2 + 1], outline=dark_shadow_rgb, width=shadow_width)
        # Draw the primary vibrant color bounding box
        draw.rectangle([x1, y1, x2, y2], outline=primary_rgb, width=line_width)

        # Construct label badge text
        label_parts = []
        if show_labels:
            label_parts.append(class_name)
        if show_scores:
            label_parts.append(f"{score:.2f}")
        badge_text = " ".join(label_parts) if label_parts else f"#{i+1}"

        # Calculate text bounding dimensions
        try:
            bbox = font.getbbox(badge_text)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
        except AttributeError:
            text_w, text_h = draw.textsize(badge_text, font=font)

        padding_x = 6
        padding_y = 3
        badge_w = text_w + padding_x * 2
        badge_h = text_h + padding_y * 2

        # Position badge above the box if room permits, otherwise inside
        badge_y1 = y1 - badge_h if y1 >= badge_h else y1
        badge_y2 = badge_y1 + badge_h
        badge_x1 = x1
        badge_x2 = min(float(w), x1 + badge_w)

        # Draw filled badge background with dark drop shadow
        draw.rectangle([badge_x1, badge_y1, badge_x2, badge_y2], fill=primary_rgb)
        # Draw contrast text (dark navy text on bright teal badge)
        text_x = badge_x1 + padding_x
        text_y = badge_y1 + padding_y - 1
        draw.text((text_x, text_y), badge_text, fill=(10, 20, 40), font=font)

    return annotated


def to_png_bytes(image: Image.Image) -> bytes:
    """Encodes a PIL Image into PNG bytes for in-memory HTTP download."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", quality=95, optimize=True)
    return buffer.getvalue()


def to_dataframe(result: DetectionResult) -> pd.DataFrame:
    """
    Transforms detection results into a clean tabular pandas DataFrame.
    """
    if result.count == 0:
        return pd.DataFrame(
            columns=["Index", "Class", "Confidence", "x_min (px)", "y_min (px)", "x_max (px)", "y_max (px)", "Width (px)", "Height (px)"]
        )

    records = []
    for i, (box, score, class_name) in enumerate(zip(result.boxes, result.scores, result.class_names), start=1):
        x1, y1, x2, y2 = box
        bw = round(x2 - x1, 2)
        bh = round(y2 - y1, 2)
        records.append({
            "Index": i,
            "Class": class_name,
            "Confidence": round(score, 4),
            "x_min (px)": x1,
            "y_min (px)": y1,
            "x_max (px)": x2,
            "y_max (px)": y2,
            "Width (px)": bw,
            "Height (px)": bh,
        })
    return pd.DataFrame(records)


def to_json_str(result: DetectionResult) -> str:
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
        },
        "detections": [
            {
                "index": i + 1,
                "class_name": class_name,
                "label_id": label,
                "confidence": score,
                "bbox_xyxy": box,
                "width": round(box[2] - box[0], 2),
                "height": round(box[3] - box[1], 2),
            }
            for i, (box, score, label, class_name) in enumerate(
                zip(result.boxes, result.scores, result.labels, result.class_names)
            )
        ]
    }
    return json.dumps(data, indent=2)
