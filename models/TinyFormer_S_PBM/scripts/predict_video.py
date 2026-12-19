"""
Live Carotid Artery Video / Webcam Inference for TinyFormer-S-PBM
=================================================================
Separates pure model inference (`TinyFormerDetector` + `TemporalBoxSmoother`)
from OpenCV rendering so the inference core can be reused directly in a PyQt
desktop application.

Note: Object detection output alone does not establish clinical suitability;
all predictions require expert sonographer verification.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from src.inference import TemporalBoxSmoother, TinyFormerDetector


def draw_detections(
    frame_bgr: np.ndarray,
    boxes: List[List[float]],
    scores: List[float],
    latency_ms: float,
    fps: float,
) -> np.ndarray:
    """Renders artery bounding boxes, confidence, latency, and FPS onto a BGR frame."""
    vis = frame_bgr.copy()
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 229, 0), 2)
        cv2.putText(
            vis,
            f"artery {score:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 229, 0),
            2,
        )

    status_color = (0, 220, 120) if boxes else (0, 165, 255)
    status_txt = f"Artery: {len(boxes)} | {latency_ms:.1f} ms | {fps:.1f} FPS"
    cv2.putText(vis, status_txt, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Live ultrasound video/webcam artery detection")
    parser.add_argument("--source", type=str, default="0", help="Webcam index (e.g. 0) or path to video file")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PACKAGE_ROOT / "configs" / "tinyformer_s_pbm.yaml"),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PACKAGE_ROOT / "checkpoints" / "best_tinyformer_s_pbm.pth"),
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--smooth", action="store_true", help="Enable temporal EMA box smoothing")
    parser.add_argument("--smooth-alpha", type=float, default=0.6, help="EMA smoothing factor (0..1)")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--output", type=str, default=None, help="Optional output video path (.mp4)")
    parser.add_argument("--no-display", action="store_true", help="Run headless without OpenCV GUI window")
    args = parser.parse_args()

    detector = TinyFormerDetector(
        model_cfg_path=Path(args.config),
        checkpoint_path=Path(args.checkpoint),
        device=args.device,
    )
    detector.load()
    smoother = TemporalBoxSmoother(alpha=args.smooth_alpha) if args.smooth else None

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    # Minimize internal frame buffering for live low-latency streams
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {args.source}")

    writer = None
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))

    print("Starting live inference. Press 'q' or 'ESC' to exit cleanly.")
    try:
        while True:
            t_loop = time.perf_counter()
            ret, frame_bgr = cap.read()
            if not ret:
                break

            pred = detector.predict_bgr(frame_bgr, conf_threshold=args.conf)
            boxes, scores = pred.boxes_xyxy, pred.scores
            if smoother is not None:
                boxes, scores = smoother.update(boxes, scores)

            loop_fps = 1.0 / max(1e-6, time.perf_counter() - t_loop)
            annotated = draw_detections(frame_bgr, boxes, scores, pred.latency_ms, loop_fps)

            if writer is not None:
                writer.write(annotated)

            if not args.no_display:
                cv2.imshow("TinyFormer-S-PBM Live Artery Detection", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # 'q' or ESC
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
