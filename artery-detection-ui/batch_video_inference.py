"""
Ultrasound CINE-Loop & Video Vascular Tracking Module
=====================================================
Processes dynamic ultrasound video sequences or multi-frame B-mode series,
tracks arterial structures across cardiac cycles, and computes real-time
hemodynamic pulsatility waveforms (systolic peak, diastolic trough, strain).
"""

import io
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import pandas as pd
from PIL import Image

from inference import ArteryDetector, DetectionResult
from calibration import (
    pixel_to_mm,
    pixel_area_to_mm2,
    calculate_hemodynamic_metrics,
    classify_vessel_caliber,
)
from visualization import annotate_image


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Computes Intersection-over-Union (IoU) between two [x1, y1, x2, y2] bounding boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


class UltrasoundCINETracker:
    """
    Temporal tracking engine for ultrasound artery dynamics across cardiac cycles.
    """

    def __init__(self, detector: ArteryDetector, mm_per_pixel: float = 0.05, fps: float = 15.0):
        self.detector = detector
        self.mm_per_pixel = mm_per_pixel
        self.fps = fps

    def process_frames(
        self,
        frames: List[Image.Image],
        conf_threshold: float = 0.35,
        color_hex: str = "#00E5FF",
        box_style: str = "Clinical HUD",
    ) -> Dict[str, Any]:
        """
        Analyzes a sequence of ultrasound frames and tracks the primary artery.

        Returns:
            Dict containing:
                - temporal_df: DataFrame of frame-by-frame vascular measurements
                - summary_metrics: Hemodynamic pulsatility statistics
                - annotated_frames: List of annotated PIL Images
                - detection_rate_pct: Percentage of frames with positive detection
        """
        records = []
        annotated_frames = []
        diameters_mm = []
        last_box = None

        total_frames = len(frames)
        detected_frames_count = 0

        for frame_idx, frame in enumerate(frames):
            time_sec = round(frame_idx / max(1.0, self.fps), 3)
            res = self.detector.predict(frame, conf_threshold=conf_threshold)

            # Annotate current frame
            annotated = annotate_image(
                frame,
                res,
                color_hex=color_hex,
                box_style=box_style,
                show_calipers=True,
                mm_per_pixel=self.mm_per_pixel,
            )
            annotated_frames.append(annotated)

            if res.count > 0:
                detected_frames_count += 1
                # Select the box matching the tracked artery (highest IoU with last frame, or highest score)
                best_box_idx = 0
                if last_box is not None and len(res.boxes) > 1:
                    ious = [compute_iou(b, last_box) for b in res.boxes]
                    best_box_idx = int(np.argmax(ious))
                    # Fallback to highest confidence if all IoUs are 0
                    if ious[best_box_idx] < 0.05:
                        best_box_idx = int(np.argmax(res.scores))

                tracked_box = res.boxes[best_box_idx]
                tracked_score = res.scores[best_box_idx]
                last_box = tracked_box

                bw_px = tracked_box[2] - tracked_box[0]
                bh_px = tracked_box[3] - tracked_box[1]
                area_px2 = bw_px * bh_px

                bw_mm = pixel_to_mm(bw_px, self.mm_per_pixel)
                bh_mm = pixel_to_mm(bh_px, self.mm_per_pixel)
                area_mm2 = pixel_area_to_mm2(area_px2, self.mm_per_pixel)

                # Estimated lumen diameter is average of width and height
                eff_diameter_mm = round((bw_mm + bh_mm) / 2.0, 2)
                diameters_mm.append(eff_diameter_mm)

                records.append({
                    "Frame": frame_idx + 1,
                    "Time (s)": time_sec,
                    "Detected": True,
                    "Confidence": round(tracked_score, 4),
                    "Width (px)": round(bw_px, 1),
                    "Height (px)": round(bh_px, 1),
                    "Width (mm)": bw_mm,
                    "Height (mm)": bh_mm,
                    "Lumen Diameter (mm)": eff_diameter_mm,
                    "Lumen Area (mm²)": area_mm2,
                    "x1": round(tracked_box[0], 1),
                    "y1": round(tracked_box[1], 1),
                    "x2": round(tracked_box[2], 1),
                    "y2": round(tracked_box[3], 1),
                })
            else:
                records.append({
                    "Frame": frame_idx + 1,
                    "Time (s)": time_sec,
                    "Detected": False,
                    "Confidence": 0.0,
                    "Width (px)": 0.0,
                    "Height (px)": 0.0,
                    "Width (mm)": 0.0,
                    "Height (mm)": 0.0,
                    "Lumen Diameter (mm)": None,
                    "Lumen Area (mm²)": 0.0,
                    "x1": None,
                    "y1": None,
                    "x2": None,
                    "y2": None,
                })

        df = pd.DataFrame(records)
        hemodynamics = calculate_hemodynamic_metrics(diameters_mm)
        detection_rate = round((detected_frames_count / max(1, total_frames)) * 100.0, 1)

        caliber_assessment = classify_vessel_caliber(hemodynamics.get("d_mean_mm", 0.0))

        return {
            "temporal_df": df,
            "hemodynamics": hemodynamics,
            "caliber_assessment": caliber_assessment,
            "annotated_frames": annotated_frames,
            "total_frames": total_frames,
            "detected_frames": detected_frames_count,
            "detection_rate_pct": detection_rate,
        }

    def process_video_file(
        self,
        video_bytes: bytes,
        conf_threshold: float = 0.35,
        max_frames: int = 90,
        color_hex: str = "#00E5FF",
    ) -> Dict[str, Any]:
        """
        Ingests video bytes, extracts frames via OpenCV, and runs temporal tracking.
        """
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            tf.write(video_bytes)
            temp_path = tf.name

        try:
            cap = cv2.VideoCapture(temp_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0 or np.isnan(fps):
                fps = 15.0
            self.fps = fps

            frames = []
            while cap.isOpened() and len(frames) < max_frames:
                ret, frame_bgr = cap.read()
                if not ret:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(frame_rgb))
            cap.release()

            if not frames:
                raise ValueError("Could not decode any valid video frames from input.")

            return self.process_frames(frames, conf_threshold=conf_threshold, color_hex=color_hex)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


def frames_to_animated_gif(frames: List[Image.Image], duration_ms: int = 66) -> bytes:
    """Encodes a sequence of PIL images into an in-memory animated GIF."""
    if not frames:
        return b""
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return buf.getvalue()
