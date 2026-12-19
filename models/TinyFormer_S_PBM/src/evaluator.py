"""
Evaluation & Visualization Suite for TinyFormer-S-PBM
=====================================================
Evaluates a trained checkpoint on val/test ultrasound splits and generates:
  - mAP@50, mAP@50:95 (via faster_coco_eval), Precision, Recall, F1, Mean IoU, Latency, FPS
  - Confusion matrix plot, PR curve, training/val loss curves, prediction samples
  - CSV and JSON evaluation summaries
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .dataset import UltrasoundArteryDataset
from .inference import TinyFormerDetector
from .metrics import compute_detection_metrics
from .utils import PACKAGE_ROOT, load_yaml, resolve_path


def _plot_confusion_matrix(tp: int, fp: int, fn: int, out_path: Path) -> None:
    matrix = np.array([[tp, fn], [fp, 0]], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Artery", "Missed (FN)"])
    ax.set_yticklabels(["GT Artery", "Background (FP)"])
    ax.set_title("Detection Confusion Summary")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_pr_curve(recall: List[float], precision: List[float], ap50: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(recall, precision, color="#0284C7", linewidth=2, label=f"AP@50 = {ap50:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Artery)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_training_logs(log_txt_path: Path, out_path: Path) -> bool:
    if not log_txt_path.is_file():
        return False
    epochs, train_losses, val_maps = [], [], []
    with open(log_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                epochs.append(rec.get("epoch", len(epochs)))
                train_losses.append(rec.get("train_loss", np.nan))
                bbox_stats = rec.get("test_coco_eval_bbox", [])
                val_maps.append(bbox_stats[0] if bbox_stats else np.nan)
            except json.JSONDecodeError:
                continue
    if not epochs:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, train_losses, marker="o", color="#DC2626")
    ax1.set_title("Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_maps, marker="s", color="#059669")
    ax2.set_title("Validation mAP@50:95")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mAP")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def _compute_coco_map(ann_file: Path, coco_preds: List[Dict[str, Any]]) -> Dict[str, float]:
    if not coco_preds:
        return {"mAP_50_95": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}
    try:
        from faster_coco_eval import COCO, COCOeval_faster  # type: ignore

        coco_gt = COCO(str(ann_file))
        coco_dt = coco_gt.loadRes(coco_preds)
        ev = COCOeval_faster(coco_gt, coco_dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        return {
            "mAP_50_95": round(float(ev.stats[0]), 4),
            "mAP_50": round(float(ev.stats[1]), 4),
            "mAP_75": round(float(ev.stats[2]), 4),
        }
    except Exception:
        return {"mAP_50_95": 0.0, "mAP_50": 0.0, "mAP_75": 0.0}


def evaluate_checkpoint(
    model_cfg_path: Path,
    checkpoint_path: Path,
    split: str = "test",
    max_samples: Optional[int] = None,
    vis_count: int = 8,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Runs full evaluation on `split` ('val' or 'test') and exports plots + CSV/JSON."""
    m_cfg = load_yaml(model_cfg_path)
    d_cfg = load_yaml(resolve_path(m_cfg["dataset"]["config_path"], PACKAGE_ROOT))

    images_dir = resolve_path(d_cfg["paths"]["images_dir"], PACKAGE_ROOT)
    ann_key = "test_coco_json" if split == "test" else "val_coco_json"
    ann_file = resolve_path(d_cfg["paths"][ann_key], PACKAGE_ROOT)

    eval_cfg = m_cfg.get("evaluation", {})
    iou_thr = float(eval_cfg.get("iou_threshold", 0.50))
    conf_thr = float(eval_cfg.get("confidence_threshold", 0.25))

    dataset = UltrasoundArteryDataset(images_dir=images_dir, ann_file=ann_file, max_samples=max_samples)
    detector = TinyFormerDetector(model_cfg_path=model_cfg_path, checkpoint_path=checkpoint_path, device=device)
    detector.load()

    out_dir = resolve_path(m_cfg["logging"]["outputs_dir"], PACKAGE_ROOT) / f"eval_{split}"
    vis_dir = out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    preds_list: List[Dict[str, Any]] = []
    gts_list: List[Dict[str, Any]] = []
    coco_preds: List[Dict[str, Any]] = []
    latencies: List[float] = []

    for idx in range(len(dataset)):
        pil_img, target = dataset[idx]
        # Run with low threshold (0.01) for full PR/COCO curve, metric function filters by conf_thr
        pred = detector.predict_pil(pil_img, conf_threshold=0.01)
        latencies.append(pred.latency_ms)

        preds_list.append({"boxes_xyxy": pred.boxes_xyxy, "scores": pred.scores})
        gts_list.append({"boxes_xyxy": target["boxes_xyxy"]})

        for box, score, label in zip(pred.boxes_xyxy, pred.scores, pred.labels):
            x1, y1, x2, y2 = box
            coco_preds.append({
                "image_id": int(target["image_id"]),
                "category_id": int(label),
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "score": round(float(score), 5),
            })

        if idx < vis_count:
            frame_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            for gt_b in target["boxes_xyxy"]:
                cv2.rectangle(frame_bgr, (int(gt_b[0]), int(gt_b[1])), (int(gt_b[2]), int(gt_b[3])), (0, 255, 0), 2)
            for pb, ps in zip(pred.boxes_xyxy, pred.scores):
                if ps >= conf_thr:
                    cv2.rectangle(frame_bgr, (int(pb[0]), int(pb[1])), (int(pb[2]), int(pb[3])), (255, 229, 0), 2)
                    cv2.putText(frame_bgr, f"artery {ps:.2f}", (int(pb[0]), max(15, int(pb[1]) - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 229, 0), 1)
            cv2.imwrite(str(vis_dir / f"sample_{idx:03d}.png"), frame_bgr)

    metrics = compute_detection_metrics(preds_list, gts_list, iou_threshold=iou_thr, conf_threshold=conf_thr)
    coco_stats = _compute_coco_map(ann_file, coco_preds)

    mean_latency = round(float(np.mean(latencies)), 2) if latencies else 0.0
    fps = round(1000.0 / mean_latency, 2) if mean_latency > 0 else 0.0

    summary = {
        "split": split,
        "checkpoint": str(checkpoint_path),
        "num_images": len(dataset),
        "mAP_50": coco_stats["mAP_50"] if coco_stats["mAP_50"] > 0 else metrics["mAP_50"],
        "mAP_50_95": coco_stats["mAP_50_95"],
        "mAP_75": coco_stats["mAP_75"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "mean_iou": metrics["mean_iou"],
        "tp": metrics["tp"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "mean_latency_ms": mean_latency,
        "fps": fps,
    }

    _plot_confusion_matrix(metrics["tp"], metrics["fp"], metrics["fn"], out_dir / "confusion_matrix.png")
    _plot_pr_curve(metrics["pr_recall"], metrics["pr_precision"], summary["mAP_50"], out_dir / "pr_curve.png")
    _plot_training_logs(resolve_path(m_cfg["logging"]["outputs_dir"], PACKAGE_ROOT) / "log.txt", out_dir / "loss_curves.png")

    with open(out_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / "evaluation_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    return summary
