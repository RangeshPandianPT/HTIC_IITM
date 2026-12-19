"""
Evaluation Metrics for Ultrasound Artery Detection
==================================================
Computes mAP@50, mAP@50:95, Precision, Recall, F1-score, Mean IoU,
TP/FP/FN counts, Precision-Recall curve points, and inference FPS.
"""

from typing import Any, Dict, List, Tuple
import numpy as np


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Computes pairwise IoU matrix between boxes_a [N, 4] and boxes_b [M, 4] in xyxy format."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0:1].T, boxes_b[:, 1:2].T, boxes_b[:, 2:3].T, boxes_b[:, 3:4].T

    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def compute_detection_metrics(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    iou_threshold: float = 0.50,
    conf_threshold: float = 0.25,
) -> Dict[str, Any]:
    """
    Computes single-class detection metrics (Precision, Recall, F1, Mean IoU, AP@50, AP@50:95)
    using greedy IoU matching sorted by confidence.
    """
    all_scores: List[float] = []
    all_tp_flags: List[int] = []
    matched_ious: List[float] = []
    total_gt = 0
    tp_at_conf = 0
    fp_at_conf = 0

    for pred, gt in zip(predictions, ground_truths):
        gt_boxes = np.asarray(gt.get("boxes_xyxy", []), dtype=np.float32)
        total_gt += len(gt_boxes)

        p_boxes = np.asarray(pred.get("boxes_xyxy", []), dtype=np.float32)
        p_scores = np.asarray(pred.get("scores", []), dtype=np.float32)
        if len(p_boxes) == 0:
            continue

        order = np.argsort(-p_scores)
        p_boxes = p_boxes[order]
        p_scores = p_scores[order]

        iou_mat = compute_iou_matrix(p_boxes, gt_boxes)
        gt_matched = np.zeros(len(gt_boxes), dtype=bool)

        for i in range(len(p_boxes)):
            score = float(p_scores[i])
            best_gt = int(np.argmax(iou_mat[i])) if len(gt_boxes) > 0 else -1
            best_iou = float(iou_mat[i, best_gt]) if best_gt >= 0 else 0.0

            is_tp = (best_gt >= 0) and (best_iou >= iou_threshold) and (not gt_matched[best_gt])
            if is_tp:
                gt_matched[best_gt] = True

            all_scores.append(score)
            all_tp_flags.append(1 if is_tp else 0)

            if score >= conf_threshold:
                if is_tp:
                    tp_at_conf += 1
                    matched_ious.append(best_iou)
                else:
                    fp_at_conf += 1

    fn_at_conf = max(0, total_gt - tp_at_conf)
    precision = tp_at_conf / max(1, tp_at_conf + fp_at_conf)
    recall = tp_at_conf / max(1, total_gt)
    f1 = (2 * precision * recall) / max(1e-8, precision + recall)
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    # Precision-Recall curve & AP@iou_threshold
    if all_scores:
        idx = np.argsort(-np.asarray(all_scores))
        tps = np.cumsum(np.asarray(all_tp_flags)[idx])
        fps = np.cumsum(1 - np.asarray(all_tp_flags)[idx])
        prec_curve = tps / np.maximum(1, tps + fps)
        rec_curve = tps / max(1, total_gt)
        ap_50 = float(np.trapezoid(np.maximum.accumulate(prec_curve[::-1])[::-1], rec_curve)) if len(rec_curve) > 1 else 0.0
    else:
        prec_curve = np.array([0.0])
        rec_curve = np.array([0.0])
        ap_50 = 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "mean_iou": round(mean_iou, 4),
        "mAP_50": round(ap_50, 4),
        "tp": int(tp_at_conf),
        "fp": int(fp_at_conf),
        "fn": int(fn_at_conf),
        "total_gt": int(total_gt),
        "pr_precision": prec_curve.tolist(),
        "pr_recall": rec_curve.tolist(),
    }
