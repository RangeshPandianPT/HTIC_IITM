"""
TinyFormer-S-PBM Training Entry Point
=====================================
Runs training (or `--dry-run` validation) using `configs/tinyformer_s_pbm.yaml`.
Saves checkpoints to `models/TinyFormer_S_PBM/checkpoints/` (`best_tinyformer_s_pbm.pth`
and `last_tinyformer_s_pbm.pth`).
"""

import argparse
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from src.trainer import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TinyFormer-S-PBM on ultrasound artery dataset")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PACKAGE_ROOT / "configs" / "tinyformer_s_pbm.yaml"),
        help="Path to tinyformer_s_pbm.yaml",
    )
    parser.add_argument(
        "--dataset-config",
        type=str,
        default=None,
        help="Optional override path to dataset_config.yaml",
    )
    parser.add_argument("-r", "--resume", type=str, default=None, help="Resume training from checkpoint (.pth)")
    parser.add_argument("-t", "--tuning", type=str, default=None, help="Fine-tune from pretrained COCO checkpoint (.pth)")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and official TinyFormer init without training")
    args = parser.parse_args()

    run_training(
        model_cfg_path=Path(args.config),
        dataset_cfg_path=Path(args.dataset_config) if args.dataset_config else None,
        resume_path=args.resume,
        tuning_path=args.tuning,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
