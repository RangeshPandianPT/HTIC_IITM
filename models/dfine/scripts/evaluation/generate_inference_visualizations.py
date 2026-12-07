"""
generate_inference_visualizations.py
Generates visual prediction panels comparing Ground Truth vs. D-FINE Nano predictions
covering True Positives, False Positives, False Negatives, and True Negatives.
"""

import os
import sys
import json
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(WORKSPACE_ROOT, 'D-FINE'))
from src.core import YAMLConfig

def box_iou(box1, box2):
    # box format: [x1, y1, x2, y2]
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

def run_visual_analysis():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config_path = os.path.join(WORKSPACE_ROOT, 'D-FINE', 'configs', 'dfine', 'custom', 'dfine_hgnetv2_n_patient_split.yml')
    if not os.path.exists(config_path):
        config_path = os.path.join(WORKSPACE_ROOT, 'D-FINE', 'configs', 'dfine', 'custom', 'dfine_hgnetv2_n_artery_local.yml')
    
    ckpt_path = os.path.join(WORKSPACE_ROOT, 'Output', 'dfine_hgnetv2_n_patient_split', 'best_stg1.pth')
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(WORKSPACE_ROOT, 'D-FINE', 'output', 'dfine_hgnetv2_n_htic', 'last.pth')
    
    cfg = YAMLConfig(config_path)
    model = cfg.model.to(device)
    state = torch.load(ckpt_path, map_location='cpu')
    weights = state['ema']['module'] if ('ema' in state and 'module' in state['ema']) else state['model']
    model.load_state_dict(weights)
    model.eval()
    
    postprocessor = cfg.postprocessor.to(device)
    
    val_ann_path = os.path.join(WORKSPACE_ROOT, 'annotations', 'instances_val_patient_split.json')
    if not os.path.exists(val_ann_path):
        val_ann_path = os.path.join(WORKSPACE_ROOT, 'annotations', 'instances_val.json')
    with open(val_ann_path, 'r') as f:
        val_coco = json.load(f)
        
    img_map = {img['id']: img for img in val_coco['images']}
    anns_by_img = {}
    for ann in val_coco['annotations']:
        img_id = ann['image_id']
        if img_id not in anns_by_img:
            anns_by_img[img_id] = []
        anns_by_img[img_id].append(ann['bbox']) # [x, y, w, h]
        
    print(f"Loaded {len(img_map)} validation images and {len(val_coco['annotations'])} annotations.")
    
    # Analyze first 300 validation images to collect representative error categories
    tp_samples = []
    fp_samples = []
    fn_samples = []
    tn_samples = []
    
    for img_id in range(1, 350):
        if img_id not in img_map:
            continue
        info = img_map[img_id]
        img_p = os.path.join('images/val', info['file_name'])
        if not os.path.exists(img_p):
            continue
            
        pil_img = Image.open(img_p).convert('RGB')
        orig_w, orig_h = pil_img.size
        resized_img = pil_img.resize((640, 640))
        img_tensor = torch.from_numpy(np.array(resized_img)).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(device)
        
        orig_sizes = torch.tensor([[orig_h, orig_w]], device=device)
        
        with torch.no_grad():
            outputs = model(img_tensor)
            results = postprocessor(outputs, orig_sizes)
            
        res = results[0]
        scores = res['scores'].cpu().numpy()
        labels = res['labels'].cpu().numpy()
        boxes = res['boxes'].cpu().numpy() # [x1, y1, x2, y2]
        
        # Filter predictions by confidence threshold 0.35
        conf_mask = scores >= 0.35
        pred_boxes = boxes[conf_mask]
        pred_scores = scores[conf_mask]
        
        gt_boxes_xyxy = []
        for b in anns_by_img.get(img_id, []):
            gt_boxes_xyxy.append([b[0], b[1], b[0] + b[2], b[1] + b[3]])
            
        # Categorize
        if len(gt_boxes_xyxy) > 0 and len(pred_boxes) > 0:
            # Check IoU
            best_iou = max([box_iou(pred_boxes[0], gt) for gt in gt_boxes_xyxy])
            if best_iou >= 0.70 and len(tp_samples) < 2:
                tp_samples.append((info['file_name'], pil_img, gt_boxes_xyxy, pred_boxes, pred_scores, f"True Positive (IoU={best_iou:.2f})"))
            elif best_iou < 0.40 and len(fn_samples) < 2:
                fn_samples.append((info['file_name'], pil_img, gt_boxes_xyxy, pred_boxes, pred_scores, f"Imprecise / Missed Boundary (IoU={best_iou:.2f})"))
        elif len(gt_boxes_xyxy) > 0 and len(pred_boxes) == 0:
            if len(fn_samples) < 2:
                fn_samples.append((info['file_name'], pil_img, gt_boxes_xyxy, pred_boxes, pred_scores, "False Negative (Missed Detection)"))
        elif len(gt_boxes_xyxy) == 0 and len(pred_boxes) > 0:
            if len(fp_samples) < 2:
                fp_samples.append((info['file_name'], pil_img, gt_boxes_xyxy, pred_boxes, pred_scores, f"False Positive on Background (Conf={pred_scores[0]:.2f})"))
        elif len(gt_boxes_xyxy) == 0 and len(pred_boxes) == 0:
            if len(tn_samples) < 2:
                tn_samples.append((info['file_name'], pil_img, gt_boxes_xyxy, pred_boxes, pred_scores, "Correct Rejection (True Background Strip)"))
                
    all_cases = tp_samples + fn_samples + fp_samples + tn_samples
    print(f"Collected {len(all_cases)} representative evaluation cases for visualization.")
    
    fig, axes = plt.subplots(len(all_cases), 1, figsize=(14, len(all_cases) * 2.3))
    for idx, (fname, img, gts, preds, pscores, category_desc) in enumerate(all_cases):
        ax = axes[idx]
        ax.imshow(img)
        
        # Draw GT in Lime Green
        for gt in gts:
            x1, y1, x2, y2 = gt
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.5, edgecolor='lime', facecolor='none')
            ax.add_patch(rect)
            ax.text(x1, max(0, y1 - 4), "Ground Truth Artery", color='lime', fontsize=9, weight='bold',
                    bbox=dict(facecolor='black', alpha=0.7, pad=1, edgecolor='none'))
            
        # Draw Pred in Cyan/Orange
        for pbox, psc in zip(preds, pscores):
            x1, y1, x2, y2 = pbox
            edgecolor = 'cyan' if 'Positive' in category_desc else 'coral'
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, linestyle='--', edgecolor=edgecolor, facecolor='none')
            ax.add_patch(rect)
            ax.text(x1, min(120, y2 + 10), f"Pred: Artery ({psc*100:.1f}%)", color=edgecolor, fontsize=9, weight='bold',
                    bbox=dict(facecolor='black', alpha=0.7, pad=1, edgecolor='none'))
            
        ax.set_title(f"[{category_desc}] File: {fname}", fontsize=11, loc='left', color='darkblue')
        ax.set_xlim(0, 1024)
        ax.set_ylim(128, 0)
        ax.axis('off')
        
    plt.tight_layout()
    out_img_path = os.path.join(WORKSPACE_ROOT, 'Output', 'visualizations', 'evaluation_inference_cases.png')
    os.makedirs(os.path.dirname(out_img_path), exist_ok=True)
    plt.savefig(out_img_path, dpi=160, bbox_inches='tight')
    plt.close()
    print(f"Inference error-analysis visualization saved to: {out_img_path}")

if __name__ == '__main__':
    run_visual_analysis()
