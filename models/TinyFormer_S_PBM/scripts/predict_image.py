"""
Single-Image Artery Detection Script for TinyFormer-S-PBM
=========================================================
Runs inference on an ultrasound image and saves an annotated output image.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from src.inference import TinyFormerDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TinyFormer-S-PBM inference on a single image")
    parser.add_argument("--image", type=str, required=True, help="Path to input ultrasound image")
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
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--output", type=str, default=None, help="Output annotated image path")
    args = parser.parse_args()

    img_path = Path(args.image)
    pil_img = Image.open(img_path).convert("RGB")

    detector = TinyFormerDetector(
        model_cfg_path=Path(args.config),
        checkpoint_path=Path(args.checkpoint),
        device=args.device,
    )
    detector.load()
    pred = detector.predict_pil(pil_img, conf_threshold=args.conf)

    frame_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    for box, score in zip(pred.boxes_xyxy, pred.scores):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (255, 229, 0), 2)
        cv2.putText(frame_bgr, f"artery {score:.2f}", (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 229, 0), 2)

    out_path = Path(args.output) if args.output else (PACKAGE_ROOT / "outputs" / f"{img_path.stem}_pred.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), frame_bgr)
    print(f"Detected {len(pred.scores)} artery(s) in {pred.latency_ms:.2f} ms -> saved to {out_path}")


if __name__ == "__main__":
    main()
