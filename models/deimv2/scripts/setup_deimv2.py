"""
DEIMv2 Workspace Setup Script
=============================
Prepares models/deimv2/DEIMv2 for training on a high-GPU PC:
  1. Clones https://github.com/Intellindust-AI-Lab/DEIMv2.git (if missing)
  2. Verifies shared patient-split dataset (images/ & annotations/) and CUDA
  3. Installs DEIMv2 requirements (if --install-deps is passed)
  4. Syncs custom HTIC patient-split configs into DEIMv2/configs/
"""

import argparse
import os
import shutil
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEIMV2_WORKSPACE = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(DEIMV2_WORKSPACE, "..", ".."))
DEIMV2_REPO_DIR = os.path.join(DEIMV2_WORKSPACE, "DEIMv2")
DEIMV2_REPO_URL = "https://github.com/Intellindust-AI-Lab/DEIMv2.git"


def run_cmd(cmd, cwd=None):
    print(f"[RUN] {' '.join(cmd)}")
    subprocess.check_call(cmd, cwd=cwd)


def verify_environment():
    print("\n--- 1. Verifying Hardware & Shared Dataset ---")
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU only"
        print(f"PyTorch: {torch.__version__} | CUDA Available: {cuda_ok} | Device: {gpu_name}")
    except ImportError:
        print("[WARNING] PyTorch is not installed in the active Python environment.")

    required_paths = [
        os.path.join(REPO_ROOT, "images"),
        os.path.join(REPO_ROOT, "annotations", "instances_train_patient_split.json"),
        os.path.join(REPO_ROOT, "annotations", "instances_val_patient_split.json"),
        os.path.join(REPO_ROOT, "annotations", "instances_test_patient_split.json"),
    ]
    missing = [p for p in required_paths if not os.path.exists(p)]
    if missing:
        print("[WARNING] Missing shared dataset files (transfer from old PC before training):")
        for m in missing:
            print(f"  - {m}")
    else:
        print("[OK] All shared patient-split images and COCO annotations found.")


def clone_deimv2():
    print("\n--- 2. Checking DEIMv2 Repository ---")
    if os.path.isdir(os.path.join(DEIMV2_REPO_DIR, ".git")):
        print(f"[OK] DEIMv2 already cloned at: {DEIMV2_REPO_DIR}")
    else:
        run_cmd(["git", "clone", DEIMV2_REPO_URL, DEIMV2_REPO_DIR])


def install_dependencies():
    req_file = os.path.join(DEIMV2_REPO_DIR, "requirements.txt")
    if os.path.isfile(req_file):
        print("\n--- 3. Installing DEIMv2 Requirements ---")
        run_cmd([sys.executable, "-m", "pip", "install", "-r", req_file])
    else:
        print(f"[WARNING] Requirements file not found at {req_file}")


def sync_configs():
    print("\n--- 4. Syncing HTIC Patient-Split Configs into DEIMv2 ---")
    cfg_src_dir = os.path.join(DEIMV2_WORKSPACE, "configs")
    dataset_dst_dir = os.path.join(DEIMV2_REPO_DIR, "configs", "dataset")
    model_dst_dir = os.path.join(DEIMV2_REPO_DIR, "configs", "deimv2")

    os.makedirs(dataset_dst_dir, exist_ok=True)
    os.makedirs(model_dst_dir, exist_ok=True)

    ds_src = os.path.join(cfg_src_dir, "htic_patient_split_dataset.yml")
    ds_dst = os.path.join(dataset_dst_dir, "htic_patient_split_dataset.yml")
    if os.path.isfile(ds_src):
        shutil.copy2(ds_src, ds_dst)
        print(f"  Copied -> {ds_dst}")

    for fname in os.listdir(cfg_src_dir):
        if fname.endswith(".yml") and fname != "htic_patient_split_dataset.yml":
            src = os.path.join(cfg_src_dir, fname)
            dst = os.path.join(model_dst_dir, fname)
            shutil.copy2(src, dst)
            print(f"  Copied -> {dst}")


def main():
    parser = argparse.ArgumentParser(description="Setup DEIMv2 workspace for HTIC Artery Detection")
    parser.add_argument("--install-deps", action="store_true", help="Install DEIMv2/requirements.txt via pip")
    args = parser.parse_args()

    verify_environment()
    clone_deimv2()
    if args.install_deps:
        install_dependencies()
    sync_configs()
    print("\n[DONE] DEIMv2 workspace is ready. Run train_deimv2.py to start training.")


if __name__ == "__main__":
    main()
