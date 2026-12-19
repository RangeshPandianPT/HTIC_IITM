"""
Dataset Preparation & Validation Script
=======================================
Validates the existing HTIC patient-independent ultrasound dataset
(0% subject leakage, valid image/bbox bounds, zero missing images)
and writes validation reports under `models/TinyFormer_S_PBM/datasets/`.
"""

import argparse
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from src.dataset import generate_dataset_validation_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate ultrasound artery dataset for TinyFormer-S-PBM")
    parser.add_argument(
        "--dataset-config",
        type=str,
        default=str(PACKAGE_ROOT / "configs" / "dataset_config.yaml"),
        help="Path to dataset_config.yaml",
    )
    parser.add_argument(
        "--check-image-headers",
        action="store_true",
        help="Open every image header to verify actual pixel dimensions (slower on 82k images)",
    )
    args = parser.parse_args()

    report = generate_dataset_validation_report(
        dataset_cfg_path=Path(args.dataset_config),
        check_image_headers=args.check_image_headers,
    )

    print("=" * 68)
    print("DATASET VALIDATION SUMMARY")
    print("=" * 68)
    print(f"Images Dir    : {report['images_dir']}")
    print(f"Leakage Free  : {report['leakage_free']}")
    for split, info in report["splits"].items():
        print(
            f"  {split.upper():<5}: {info['num_images']:>6,} images | "
            f"{info['num_annotations']:>6,} boxes | {info['num_subjects']:>3} subjects | "
            f"missing={info['missing_images_count']} | invalid_boxes={info['invalid_boxes_count']}"
        )
    print("=" * 68)


if __name__ == "__main__":
    main()
