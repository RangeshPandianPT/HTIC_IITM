"""
Evaluation Script for TinyFormer-S-PBM
======================================
Computes mAP@50, mAP@50:95, Precision, Recall, F1-score, Mean IoU,
per-image latency, FPS, and saves confusion matrix, PR curve, loss curves,
visualization samples, CSV, and JSON reports.
"""

import argparse
import json
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from src.evaluator import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TinyFormer-S-PBM checkpoint")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PACKAGE_ROOT / "configs" / "tinyformer_s_pbm.yaml"),
        help="Path to tinyformer_s_pbm.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PACKAGE_ROOT / "checkpoints" / "best_tinyformer_s_pbm.pth"),
        help="Path to trained checkpoint (.pth)",
    )
    parser.add_argument("--split", choices=["val", "test"], default="test", help="Dataset split to evaluate")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional subset size for quick check")
    parser.add_argument("--vis-count", type=int, default=8, help="Number of visualization samples to save")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device (cuda or cpu)")
    args = parser.parse_args()

    summary = evaluate_checkpoint(
        model_cfg_path=Path(args.config),
        checkpoint_path=Path(args.checkpoint),
        split=args.split,
        max_samples=args.max_samples,
        vis_count=args.vis_count,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
