"""
monitor_training.py
Fast, zero-overhead live training monitor for D-FINE patient-independent training.
Auto-detects active training epoch (Epoch 3 / Epoch 2), displays live progress,
ETA, throughput, losses, VRAM, and full validation metrics upon completion.
Supports continuous watch mode with `--watch` or `-w`.
"""

import os
import re
import sys
import glob
import json
import time
import datetime
import argparse

OUTPUT_DIR = r"D:\HTIC\Output\dfine_hgnetv2_n_patient_split"
CSV_LOG_PATH = r"D:\HTIC\training_log_patient_split.csv"
MD_LOG_PATH = r"D:\HTIC\training_log_patient_split.md"
ARCHIVE_DIR = os.path.join(OUTPUT_DIR, "checkpoint_history")
TOTAL_STEPS = 16349

def detect_epoch_context(target_epoch=None):
    """
    Auto-detects active training epoch or completed epoch.
    Target epoch can be 1, 2, or 3.
    """
    if target_epoch == 2:
        return {
            "human_epoch": 2,
            "code_epoch": 1,
            "log_path": os.path.join(OUTPUT_DIR, "train_epoch2.log"),
            "done_flag": r"D:\HTIC\epoch1_completed.json",
            "epoch_prefix": "Epoch: [1/2]"
        }
    elif target_epoch == 3:
        return {
            "human_epoch": 3,
            "code_epoch": 2,
            "log_path": os.path.join(OUTPUT_DIR, "train_epoch3.log"),
            "done_flag": r"D:\HTIC\epoch2_completed.json",
            "epoch_prefix": "Epoch: [2/3]"
        }

    # Auto-detection: Check if epoch 3 log exists and has activity
    ep3_log = os.path.join(OUTPUT_DIR, "train_epoch3.log")
    ep2_flag = r"D:\HTIC\epoch2_completed.json"
    
    if os.path.exists(ep2_flag):
        return {
            "human_epoch": 3,
            "code_epoch": 2,
            "log_path": ep3_log,
            "done_flag": ep2_flag,
            "epoch_prefix": "Epoch: [2/3]"
        }
    
    if os.path.exists(ep3_log) and os.path.getsize(ep3_log) > 1000:
        return {
            "human_epoch": 3,
            "code_epoch": 2,
            "log_path": ep3_log,
            "done_flag": ep2_flag,
            "epoch_prefix": "Epoch: [2/3]"
        }

    # Default to Epoch 2
    return {
        "human_epoch": 2,
        "code_epoch": 1,
        "log_path": os.path.join(OUTPUT_DIR, "train_epoch2.log"),
        "done_flag": r"D:\HTIC\epoch1_completed.json",
        "epoch_prefix": "Epoch: [1/2]"
    }

def check_completed(done_flag):
    if os.path.exists(done_flag):
        try:
            with open(done_flag, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return None

def parse_latest_train_log(log_path, code_epoch):
    if not os.path.exists(log_path):
        return None
        
    latest_step_line = None
    latest_test_line = None
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "Epoch: [" in line and "eta:" in line:
                latest_step_line = line.strip()
            elif "Test:  [" in line and "eta:" in line:
                latest_test_line = line.strip()
                
    if not latest_step_line:
        if latest_test_line:
            # Currently running initial validation test pass
            m = re.findall(r"\[\s*(\d+)/(\d+)\]", latest_test_line)
            eta_m = re.search(r"eta:\s*([0-9:]+)", latest_test_line)
            time_m = re.search(r"time:\s*([0-9\.]+)", latest_test_line)
            c, t = (int(m[0][0]), int(m[0][1])) if m else (0, 2275)
            return {
                "is_testing": True,
                "curr_step": c,
                "total_step": t,
                "eta": eta_m.group(1) if eta_m else "N/A",
                "batch_time": float(time_m.group(1)) if time_m else None,
                "raw": latest_test_line
            }
        return None
        
    step_matches = re.findall(r"\[\s*(\d+)/(\d+)\]", latest_step_line)
    if len(step_matches) >= 2:
        curr_step = int(step_matches[1][0])
        total_step = int(step_matches[1][1])
    elif len(step_matches) == 1:
        curr_step = int(step_matches[0][0])
        total_step = int(step_matches[0][1])
    else:
        curr_step, total_step = 0, TOTAL_STEPS
        
    eta_match = re.search(r"eta:\s*([0-9:]+)", latest_step_line)
    lr_match = re.search(r"lr:\s*([0-9\.]+)", latest_step_line)
    loss_match = re.search(r"loss:\s*([0-9\.]+)\s*\(([0-9\.]+)\)", latest_step_line)
    vfl_match = re.search(r"loss_vfl:\s*([0-9\.]+)\s*\(([0-9\.]+)\)", latest_step_line)
    bbox_match = re.search(r"loss_bbox:\s*([0-9\.]+)\s*\(([0-9\.]+)\)", latest_step_line)
    giou_match = re.search(r"loss_giou:\s*([0-9\.]+)\s*\(([0-9\.]+)\)", latest_step_line)
    time_match = re.search(r"time:\s*([0-9\.]+)", latest_step_line)
    mem_match = re.search(r"max mem:\s*(\d+)", latest_step_line)
    
    return {
        "is_testing": False,
        "raw": latest_step_line,
        "curr_step": curr_step,
        "total_step": total_step,
        "eta": eta_match.group(1) if eta_match else "N/A",
        "lr": lr_match.group(1) if lr_match else "0.000400",
        "loss_inst": float(loss_match.group(1)) if loss_match else None,
        "loss_avg": float(loss_match.group(2)) if loss_match else None,
        "vfl_inst": float(vfl_match.group(1)) if vfl_match else None,
        "vfl_avg": float(vfl_match.group(2)) if vfl_match else None,
        "bbox_inst": float(bbox_match.group(1)) if bbox_match else None,
        "bbox_avg": float(bbox_match.group(2)) if bbox_match else None,
        "giou_inst": float(giou_match.group(1)) if giou_match else None,
        "giou_avg": float(giou_match.group(2)) if giou_match else None,
        "batch_time": float(time_match.group(1)) if time_match else None,
        "max_mem_mb": int(mem_match.group(1)) if mem_match else None,
    }

def print_status(target_epoch=None):
    ctx = detect_epoch_context(target_epoch)
    completed_data = check_completed(ctx["done_flag"])
    
    checkpoints = glob.glob(os.path.join(OUTPUT_DIR, "*.pth"))
    ckpt_info = []
    for cp in checkpoints:
        fname = os.path.basename(cp)
        sz_mb = os.path.getsize(cp) / (1024 * 1024)
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(cp)).strftime("%Y-%m-%d %H:%M:%S")
        ckpt_info.append({"name": fname, "size_mb": sz_mb, "mtime": mtime})
        
    archived_ckpts = glob.glob(os.path.join(ARCHIVE_DIR, "*.pth"))
    arch_info = []
    for cp in archived_ckpts:
        fname = os.path.basename(cp)
        sz_mb = os.path.getsize(cp) / (1024 * 1024)
        arch_info.append(f"{fname} ({sz_mb:.1f} MB)")

    print("=" * 72)
    print("           D-FINE PATIENT-INDEPENDENT TRAINING MONITOR")
    print("=" * 72)
    
    if completed_data:
        print(f"STATUS : [COMPLETED] Epoch {ctx['human_epoch']} Training & Full Validation Finished!")
        print(f"Timestamp             : {completed_data.get('timestamp')}")
        print(f"Total Batches Run     : 16,349 / 16,349 (100.0%)")
        print(f"Images Trained        : 65,398 images (Epoch {ctx['human_epoch']}) | {65398 * ctx['human_epoch']:,} cumulative total")
        print("-" * 72)
        print("Validation Results (24 Patients, 9,097 images, 5,650 artery boxes):")
        print(f"  * Val mAP@50:95     : {completed_data.get('val_mAP_50_95', 0)*100:.2f}%")
        print(f"  * Val mAP@50        : {completed_data.get('val_mAP_50', 0)*100:.2f}%")
        print(f"  * Val mAP@75        : {completed_data.get('val_mAP_75', 0)*100:.2f}%")
        prec = completed_data.get('val_precision')
        if prec:
            print(f"  * Val Precision     : {prec*100:.2f}%")
        rec = completed_data.get('val_recall') or completed_data.get('val_recall_100')
        if rec:
            print(f"  * Val Recall        : {rec*100:.2f}%")
        f1 = completed_data.get('val_f1')
        if f1:
            print(f"  * Val F1-Score      : {f1*100:.2f}%")
        fps = completed_data.get('val_fps')
        if fps:
            print(f"  * Val FP on Empty   : {fps} / 3,447 background strips")
            
        print(f"  * Final Train Loss  : {completed_data.get('train_loss', 0):.4f}")
        print(f"    - VFL Loss        : {completed_data.get('train_loss_vfl', 0):.4f}")
        print(f"    - BBox L1 Loss    : {completed_data.get('train_loss_bbox', 0):.4f}")
        print(f"    - GIoU Loss       : {completed_data.get('train_loss_giou', 0):.4f}")
        print("-" * 72)
        print("Checkpoints on Disk:")
        for cp in ckpt_info:
            print(f"  - {cp['name']} ({cp['size_mb']:.2f} MB, modified {cp['mtime']})")
        print("Archived Checkpoints:")
        for name in arch_info:
            print(f"  - {name}")
        print("=" * 72)
        return

    info = parse_latest_train_log(ctx["log_path"], ctx["code_epoch"])
    print(f"STATUS : [IN PROGRESS] Training Epoch {ctx['human_epoch']} (code epoch: {ctx['code_epoch']} / 3)")
    print(f"Log File              : {ctx['log_path']}")
    
    if info:
        if info.get("is_testing"):
            pct = (info['curr_step'] / info['total_step']) * 100.0 if info['total_step'] else 0.0
            print(f"Phase                 : Initial Pre-Training Validation Evaluation")
            print(f"Validation Progress   : {info['curr_step']:,} / {info['total_step']:,} batches ({pct:.1f}%)")
            print(f"Estimated Time Left   : {info['eta']} (hh:mm:ss)")
            print(f"Speed                 : {info['batch_time']:.4f}s / batch" if info['batch_time'] else "N/A")
        else:
            pct = (info['curr_step'] / info['total_step']) * 100.0 if info['total_step'] else 0.0
            images_in_epoch = info['curr_step'] * 4
            total_images_epoch = info['total_step'] * 4
            global_images = (65398 * (ctx['human_epoch'] - 1)) + images_in_epoch
            total_global_images = 65398 * ctx['human_epoch']
            
            print(f"Step in Epoch         : {info['curr_step']:,} / {info['total_step']:,} ({pct:.2f}%)")
            print(f"Epoch Images Processed: {images_in_epoch:,} / {total_images_epoch:,}")
            print(f"Total Cumulative Imgs : {global_images:,} / {total_global_images:,}")
            print(f"Estimated Time Left   : {info['eta']} (hh:mm:ss)")
            print(f"Batch Processing Time : {info['batch_time']:.4f}s / batch" if info['batch_time'] else "N/A")
            print(f"GPU VRAM Allocated    : {info['max_mem_mb']} MiB (~{info['max_mem_mb']/4096*100:.1f}% of 4GB)" if info['max_mem_mb'] else "N/A")
            print(f"Learning Rate         : {info['lr']}")
            print("-" * 72)
            print(f"Total Loss            : {info['loss_inst']:.4f} (Avg: {info['loss_avg']:.4f})" if info['loss_inst'] is not None else "Total Loss: N/A")
            print(f"VFL Loss              : {info['vfl_inst']:.4f} (Avg: {info['vfl_avg']:.4f})" if info['vfl_inst'] is not None else "VFL Loss: N/A")
            print(f"BBox Loss             : {info['bbox_inst']:.4f} (Avg: {info['bbox_avg']:.4f})" if info['bbox_inst'] is not None else "BBox Loss: N/A")
            print(f"GIoU Loss             : {info['giou_inst']:.4f} (Avg: {info['giou_avg']:.4f})" if info['giou_inst'] is not None else "GIoU Loss: N/A")
    else:
        print("  Initializing or waiting for first step log...")
        
    print("-" * 72)
    print("Checkpoints on Disk:")
    for cp in ckpt_info:
        print(f"  - {cp['name']} ({cp['size_mb']:.2f} MB, modified {cp['mtime']})")
    print("=" * 72)

def main():
    parser = argparse.ArgumentParser(description="Live monitor for D-FINE training")
    parser.add_argument("--epoch", "-e", type=int, choices=list(range(1, 11)), default=None, help="Specific epoch to inspect (default: auto)")
    parser.add_argument("--watch", "-w", action="store_true", help="Continuously refresh every 10 seconds")
    args = parser.parse_args()

    if args.watch:
        try:
            while True:
                os.system('cls' if os.name == 'nt' else 'clear')
                print_status(args.epoch)
                print("\n[Refreshing every 10s. Press Ctrl+C to exit]")
                time.sleep(10)
        except KeyboardInterrupt:
            print("\nMonitor exited.")
    else:
        print_status(args.epoch)

if __name__ == "__main__":
    main()
