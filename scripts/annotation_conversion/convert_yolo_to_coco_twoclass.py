"""
convert_yolo_to_coco_twoclass.py
--------------------------------
Converts HTIC YOLO annotations into standard 2-class COCO format:
  Category 0: Artery
  Category 1: Vein

Requires an external verified ground-truth mapping file (CSV or Excel)
mapping image file names or (subject_id, lid, gid) to 'artery' (0) or 'vein' (1).
"""

import os
import glob
import json
import time
import argparse
import pandas as pd

def load_ground_truth_mapping(mapping_path):
    """
    Loads verified ground truth mapping.
    Expected columns: either ('file_name', 'ground_truth_label')
    or ('subject_id', 'lid', 'gid', 'ground_truth_label')
    """
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"Mapping file not found: {mapping_path}")
        
    ext = os.path.splitext(mapping_path)[1].lower()
    if ext in ['.xlsx', '.xls']:
        df = pd.read_excel(mapping_path)
    else:
        df = pd.read_csv(mapping_path)
        
    mapping = {}
    label_norm = {
        0: 0, '0': 0, 'artery': 0, 'art': 0, 'a': 0,
        1: 1, '1': 1, 'vein': 1, 'v': 1
    }
    
    for _, row in df.iterrows():
        raw_lbl = row.get('ground_truth_label', None)
        if pd.isna(raw_lbl):
            continue
            
        norm_lbl = label_norm.get(str(raw_lbl).strip().lower() if not isinstance(raw_lbl, (int, float)) else int(raw_lbl), None)
        if norm_lbl is None:
            continue
            
        if 'file_name' in row and pd.notna(row['file_name']):
            fname = os.path.splitext(os.path.basename(str(row['file_name'])))[0]
            mapping[fname] = norm_lbl
        elif 'subject_id' in row and 'lid' in row and 'gid' in row:
            key = f"{row['subject_id']}_lid_{row['lid']}_gid_{row['gid']}".lower()
            mapping[key] = norm_lbl
            
    print(f"Loaded {len(mapping):,} verified ground-truth labels from {mapping_path}")
    return mapping

def convert_split_2cls(img_dir, label_dir, output_json, gt_mapping, img_w=1024, img_h=128, skip_unlabeled=True):
    print(f"\nProcessing split: {img_dir} -> {output_json}")
    t0 = time.time()
    
    categories = [
        {"id": 0, "name": "artery", "supercategory": "vessel"},
        {"id": 1, "name": "vein", "supercategory": "vessel"}
    ]
    
    img_files = sorted(glob.glob(os.path.join(img_dir, "*.jpeg")) + 
                       glob.glob(os.path.join(img_dir, "*.jpg")) + 
                       glob.glob(os.path.join(img_dir, "*.png")))
                       
    images = []
    annotations = []
    ann_id = 1
    
    counts = {"artery": 0, "vein": 0, "unlabeled": 0, "empty": 0}
    
    for img_id, img_path in enumerate(img_files, 1):
        file_name = os.path.basename(img_path)
        base = os.path.splitext(file_name)[0]
        
        txt_path = os.path.join(label_dir, base + ".txt")
        has_box = False
        boxes = []
        
        if os.path.exists(txt_path):
            with open(txt_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                        boxes.append((xc, yc, w, h))
                        has_box = True
                        
        if not has_box:
            counts["empty"] += 1
            # Strip has no vessel
            continue
            
        # Determine verified class ID
        cls_id = gt_mapping.get(base, None)
        if cls_id is None:
            counts["unlabeled"] += 1
            if skip_unlabeled:
                continue
            else:
                raise ValueError(f"Unlabeled vessel found for {file_name} and skip_unlabeled=False")
                
        if cls_id == 0:
            counts["artery"] += 1
        elif cls_id == 1:
            counts["vein"] += 1
            
        images.append({
            "id": img_id,
            "file_name": file_name,
            "width": img_w,
            "height": img_h
        })
        
        for xc, yc, w, h in boxes:
            bw = w * img_w
            bh = h * img_h
            x_min = max(0.0, (xc - w / 2.0) * img_w)
            y_min = max(0.0, (yc - h / 2.0) * img_h)
            
            # Boundary clipping
            if x_min + bw > img_w:
                bw = img_w - x_min
            if y_min + bh > img_h:
                bh = img_h - y_min
                
            area = max(0.0, bw * bh)
            
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cls_id,
                "bbox": [round(x_min, 2), round(y_min, 2), round(bw, 2), round(bh, 2)],
                "area": round(area, 2),
                "iscrowd": 0
            })
            ann_id += 1
            
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    coco_dict = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }
    
    with open(output_json, "w") as f:
        json.dump(coco_dict, f)
        
    print(f"  Images in split: {len(img_files):,}")
    print(f"  Empty strips (no vessel): {counts['empty']:,}")
    print(f"  Vessels unlabeled: {counts['unlabeled']:,}")
    print(f"  Vessels converted: Artery={counts['artery']:,} | Vein={counts['vein']:,}")
    print(f"  Saved {output_json} ({len(annotations):,} annotations) in {time.time() - t0:.2f}s")
    return counts

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert YOLO to 2-class COCO format using verified ground truth.")
    parser.add_argument("--mapping", type=str, required=True, help="Path to verified Artery/Vein mapping CSV/Excel")
    parser.add_argument("--skip-unlabeled", action="store_true", default=True, help="Skip records without verified label")
    args = parser.parse_args()
    
    mapping = load_ground_truth_mapping(args.mapping)
    
    convert_split_2cls("images/val", "txt_labels/val", "annotations/instances_val_2cls.json", mapping, skip_unlabeled=args.skip_unlabeled)
    convert_split_2cls("images/train", "txt_labels/train", "annotations/instances_train_2cls.json", mapping, skip_unlabeled=args.skip_unlabeled)
    if os.path.exists("images/test"):
        convert_split_2cls("images/test", "txt_labels/test", "annotations/instances_test_2cls.json", mapping, skip_unlabeled=args.skip_unlabeled)
