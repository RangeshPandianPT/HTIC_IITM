"""
create_patient_split.py
Generates patient-independent Train (190), Val (24), and Test (24) splits
from all 82,585 images across the 238 unique patients in D:/HTIC.
Preserves original dataset files completely untouched.
"""

import os
import glob
import json
import re
import random
from collections import defaultdict, Counter

def build_patient_split(seed=42):
    random.seed(seed)
    
    pattern = re.compile(r'^([^_]+)_([^_]+)_(.*?)_Lid_(\d+)_Gid_(\d+)$')
    
    # 1. Collect all images and annotations from existing directories
    splits = ['train', 'val', 'test']
    patient_records = defaultdict(list)
    patient_box_counts = defaultdict(int)
    
    total_images_scanned = 0
    total_boxes_scanned = 0
    
    workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    
    for split in splits:
        img_dir = os.path.join(workspace_root, 'images', split)
        lbl_dir = os.path.join(workspace_root, 'txt_labels', split)
        
        for f in sorted(os.listdir(img_dir)):
            if not f.lower().endswith(('.jpeg', '.jpg', '.png')):
                continue
            base = os.path.splitext(f)[0]
            m = pattern.match(base.strip())
            if not m:
                print(f"Warning: Filename does not match pattern: {f}")
                continue
                
            subj = m.group(1).strip()
            total_images_scanned += 1
            
            # Read bounding box from txt label
            txt_path = os.path.join(lbl_dir, base + '.txt')
            boxes = []
            if os.path.exists(txt_path):
                with open(txt_path, 'r') as fp:
                    for line in fp:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(float(parts[0]))
                            xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                            boxes.append((cls_id, xc, yc, w, h))
                            total_boxes_scanned += 1
                            patient_box_counts[subj] += 1
                            
            # Store relative subpath e.g. "train/filename.jpeg"
            rel_path = f"{split}/{f}"
            patient_records[subj].append({
                'rel_path': rel_path,
                'file_name': f,
                'orig_split': split,
                'base': base,
                'boxes': boxes
            })
            
    unique_patients = sorted(list(patient_records.keys()))
    print(f"Total unique patients discovered: {len(unique_patients)}")
    print(f"Total images scanned: {total_images_scanned:,}")
    print(f"Total boxes scanned:  {total_boxes_scanned:,}")
    assert len(unique_patients) == 238, f"Expected 238 patients, found {len(unique_patients)}"
    
    # Shuffle patients reproducibly
    shuffled_patients = list(unique_patients)
    random.shuffle(shuffled_patients)
    
    # Target exact counts: 190 Train, 24 Val, 24 Test
    n_train = 190
    n_val = 24
    n_test = 24
    
    train_patients = set(shuffled_patients[:n_train])
    val_patients = set(shuffled_patients[n_train:n_train + n_val])
    test_patients = set(shuffled_patients[n_train + n_val:])
    
    print(f"\nAssigned Patient Counts:")
    print(f"  Train: {len(train_patients)} patients")
    print(f"  Val:   {len(val_patients)} patients")
    print(f"  Test:  {len(test_patients)} patients")
    
    # Verify mutual exclusivity
    assert len(train_patients.intersection(val_patients)) == 0, "Train-Val patient overlap!"
    assert len(train_patients.intersection(test_patients)) == 0, "Train-Test patient overlap!"
    assert len(val_patients.intersection(test_patients)) == 0, "Val-Test patient overlap!"
    
    # Generate COCO JSONs
    new_splits = {
        'train': (train_patients, os.path.join(workspace_root, 'annotations', 'instances_train_patient_split.json')),
        'val':   (val_patients,   os.path.join(workspace_root, 'annotations', 'instances_val_patient_split.json')),
        'test':  (test_patients,  os.path.join(workspace_root, 'annotations', 'instances_test_patient_split.json'))
    }
    
    categories = [{"id": 0, "name": "artery", "supercategory": "vessel"}]
    img_w, img_h = 1024, 128
    
    split_stats = {}
    
    for split_name, (patient_set, output_json) in new_splits.items():
        images = []
        annotations = []
        ann_id = 1
        img_id = 1
        
        pos_images = 0
        neg_images = 0
        total_boxes = 0
        
        for subj in sorted(list(patient_set)):
            for rec in patient_records[subj]:
                images.append({
                    "id": img_id,
                    "file_name": rec['rel_path'],
                    "width": img_w,
                    "height": img_h
                })
                
                boxes = rec['boxes']
                if len(boxes) > 0:
                    pos_images += 1
                    for cls_id, xc, yc, w, h in boxes:
                        bw = w * img_w
                        bh = h * img_h
                        x_min = max(0.0, (xc - w / 2.0) * img_w)
                        y_min = max(0.0, (yc - h / 2.0) * img_h)
                        
                        if x_min + bw > img_w:
                            bw = img_w - x_min
                        if y_min + bh > img_h:
                            bh = img_h - y_min
                            
                        area = max(0.0, bw * bh)
                        
                        annotations.append({
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": 0, # Artery
                            "bbox": [round(x_min, 2), round(y_min, 2), round(bw, 2), round(bh, 2)],
                            "area": round(area, 2),
                            "iscrowd": 0
                        })
                        ann_id += 1
                        total_boxes += 1
                else:
                    neg_images += 1
                    
                img_id += 1
                
        coco_dict = {
            "images": images,
            "annotations": annotations,
            "categories": categories
        }
        
        with open(output_json, 'w') as f:
            json.dump(coco_dict, f)
            
        split_stats[split_name] = {
            'patients': len(patient_set),
            'images': len(images),
            'pos_images': pos_images,
            'neg_images': neg_images,
            'boxes': total_boxes,
            'pos_ratio': pos_images / len(images) * 100,
            'file': output_json
        }
        print(f"Saved {output_json}: {len(images):,} images ({pos_images:,} positive, {neg_images:,} empty), {total_boxes:,} artery boxes.")
        
    return split_stats

if __name__ == '__main__':
    build_patient_split(seed=42)
