"""
DEIMv2 Training & Evaluation Launcher
=====================================
Launches DEIMv2 training or evaluation on the shared HTIC patient-independent
ultrasound artery dataset. Supports single-GPU, multi-GPU (torchrun),
resume (-r), fine-tuning (-t), and --dry-run inspection.
"""

import argparse
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEIMV2_WORKSPACE = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEIMV2_REPO_DIR = os.path.join(DEIMV2_WORKSPACE, "DEIMv2")

VARIANT_CONFIGS = {
    "dinov3_s": "configs/deimv2/deimv2_dinov3_s_patient_split.yml",
    "dinov3_m": "configs/deimv2/deimv2_dinov3_m_coco.yml",
    "dinov3_l": "configs/deimv2/deimv2_dinov3_l_coco.yml",
    "dinov3_x": "configs/deimv2/deimv2_dinov3_x_coco.yml",
    "hgnetv2_n": "configs/deimv2/deimv2_hgnetv2_n_coco.yml",
}


def build_command(args) -> list:
    config_rel = args.config or VARIANT_CONFIGS[args.variant]
    output_dir = args.output_dir or os.path.join(
        DEIMV2_WORKSPACE, "outputs", f"deimv2_{args.variant}_{args.epochs}ep"
    )

    if args.gpus > 1:
        cmd = [
            "torchrun",
            f"--master_port={args.port}",
            f"--nproc_per_node={args.gpus}",
            "train.py",
        ]
    else:
        cmd = [sys.executable, "train.py"]

    cmd.extend(["-c", config_rel])

    if args.use_amp:
        cmd.append("--use-amp")
    if args.resume:
        cmd.extend(["-r", args.resume])
    if args.tuning:
        cmd.extend(["-t", args.tuning])
    if args.test_only:
        cmd.append("--test-only")

    # Apply runtime hyperparameter overrides
    stop_epoch = max(1, args.epochs - 5)
    overrides = [
        f"epochs={args.epochs}",
        f"output_dir={output_dir}",
        f"train_dataloader.total_batch_size={args.batch_size}",
        f"val_dataloader.total_batch_size={args.batch_size}",
        f"train_dataloader.num_workers={args.num_workers}",
        f"val_dataloader.num_workers={args.num_workers}",
        f"train_dataloader.collate_fn.stop_epoch={stop_epoch}",
    ]

    # Ensure non-custom base configs still point to HTIC patient-split dataset & 1 class
    if args.variant != "dinov3_s" or args.config:
        overrides.extend([
            "num_classes=1",
            "remap_mscoco_category=False",
            "train_dataloader.dataset.img_folder=../../../images",
            "train_dataloader.dataset.ann_file=../../../annotations/instances_train_patient_split.json",
            "val_dataloader.dataset.img_folder=../../../images",
            "val_dataloader.dataset.ann_file=../../../annotations/instances_val_patient_split.json",
        ])

    cmd.append("-u")
    cmd.extend(overrides)
    return cmd


def main():
    parser = argparse.ArgumentParser(description="Launch DEIMv2 Artery Detection Training")
    parser.add_argument("--variant", choices=list(VARIANT_CONFIGS.keys()), default="dinov3_s",
                        help="DEIMv2 model size/backbone variant")
    parser.add_argument("--config", type=str, default=None, help="Optional custom config path relative to DEIMv2/")
    parser.add_argument("--epochs", type=int, default=50, help="Total training epochs (recommended: 25-50)")
    parser.add_argument("--batch-size", type=int, default=16, help="Total batch size across GPUs")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers (use 0-2 on Windows if needed)")
    parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs (>1 uses torchrun DDP)")
    parser.add_argument("--port", type=int, default=7777, help="torchrun master port")
    parser.add_argument("--resume", "-r", type=str, default=None, help="Resume checkpoint path (.pth)")
    parser.add_argument("--tuning", "-t", type=str, default=None, help="Pretrained checkpoint path for fine-tuning (.pth)")
    parser.add_argument("--output-dir", type=str, default=None, help="Custom output directory")
    parser.add_argument("--use-amp", action="store_true", default=True, help="Enable Automatic Mixed Precision")
    parser.add_argument("--test-only", action="store_true", help="Run evaluation only")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved command without executing")
    args = parser.parse_args()

    cmd = build_command(args)
    print("=" * 70)
    print("DEIMv2 ARTERY DETECTION LAUNCHER")
    print("=" * 70)
    print(f"Working Dir : {DEIMV2_REPO_DIR}")
    print(f"Command     : {' '.join(cmd)}")
    print("=" * 70)

    if args.dry_run:
        print("[DRY RUN] Skipping execution.")
        return

    if not os.path.isdir(DEIMV2_REPO_DIR):
        raise FileNotFoundError(
            f"DEIMv2 repository not found at {DEIMV2_REPO_DIR}. "
            f"Run 'python models/deimv2/scripts/setup_deimv2.py --install-deps' first."
        )

    subprocess.check_call(cmd, cwd=DEIMV2_REPO_DIR)


if __name__ == "__main__":
    main()
