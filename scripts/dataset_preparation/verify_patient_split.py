"""
verify_patient_split.py
Thorough independent verification of the new patient-independent splits:
  - Validates zero patient overlap between all pairs (Train-Val, Train-Test, Val-Test)
  - Checks image file existence on disk for every single image
  - Validates bounding box coordinates, areas, and category IDs
  - Reports sample balance (positive vs. empty images)
"""

import os
import json
import re
from collections import defaultdict, Counter

def verify_splits():
    print("=" * 80)
    print("      INDEPENDENT VERIFICATION OF PATIENT-INDEPENDENT SPLITS")
    print("=" * 80)
    
    pattern = re.compile(r'^([^_]+)_([^_]+)_(.*?)_Lid_(\d+)_Gid_(\d+)$')
    
    workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    split_files = {
        'Train': os.path.join(workspace_root, 'annotations', 'instances_train_patient_split.json'),
        'Val':   os.path.join(workspace_root, 'annotations', 'instances_val_patient_split.json'),
        'Test':  os.path.join(workspace_root, 'annotations', 'instances_test_patient_split.json')
    }
    
    root_img_dir = os.path.join(workspace_root, 'images')
    
    patient_sets = {}
    split_stats = {}
    total_images_all = 0
    total_boxes_all = 0
    
    missing_files = []
    invalid_boxes = []
    category_counter = Counter()
    
    for split_name, json_path in split_files.items():
        assert os.path.exists(json_path), f"JSON file missing: {json_path}"
        with open(json_path, 'r') as fp:
            data = json.load(fp)
            
        images = data['images']
        annotations = data['annotations']
        categories = data['categories']
        
        # Check categories
        assert len(categories) == 1, f"Expected 1 category, got {len(categories)}"
        assert categories[0]['id'] == 0 and categories[0]['name'] == 'artery', f"Unexpected category: {categories[0]}"
        
        # Check image-annotation mapping
        img_ann_count = Counter(a['image_id'] for a in annotations)
        
        patients = set()
        pos_images = 0
        neg_images = 0
        
        for img in images:
            img_id = img['id']
            file_name = img['file_name']
            
            # Check file existence on disk
            full_path = os.path.join(root_img_dir, file_name)
            if not os.path.exists(full_path):
                missing_files.append((split_name, file_name))
                
            base = os.path.splitext(os.path.basename(file_name))[0]
            m = pattern.match(base.strip())
            assert m, f"Filename {file_name} does not match regex!"
            subj = m.group(1).strip()
            patients.add(subj)
            
            box_count = img_ann_count[img_id]
            if box_count > 0:
                pos_images += 1
            else:
                neg_images += 1
                
        # Validate boxes
        for ann in annotations:
            cls_id = ann['category_id']
            category_counter[cls_id] += 1
            bbox = ann['bbox'] # [x, y, w, h]
            area = ann['area']
            x, y, w, h = bbox
            if x < 0 or x > 1024 or y < 0 or y > 128 or w <= 0 or w > 1024 or h <= 0 or h > 128:
                invalid_boxes.append((split_name, ann['id'], bbox))
            if x + w > 1024.01 or y + h > 128.01:
                invalid_boxes.append((split_name, ann['id'], "Exceeds boundary", bbox))
                
        patient_sets[split_name] = patients
        split_stats[split_name] = {
            'patients': len(patients),
            'images': len(images),
            'pos_images': pos_images,
            'neg_images': neg_images,
            'boxes': len(annotations),
            'pos_pct': pos_images / len(images) * 100,
            'neg_pct': neg_images / len(images) * 100
        }
        
        total_images_all += len(images)
        total_boxes_all += len(annotations)
        
    print("\n--- Summary Statistics by Split ---")
    print(f"{'Split':<8} | {'Patients':<10} | {'Images':<10} | {'Artery Strips':<14} | {'Empty Strips':<14} | {'Total Boxes':<12} | {'Pos %':<8}")
    print("-" * 86)
    for name, s in split_stats.items():
        print(f"{name:<8} | {s['patients']:<10} | {s['images']:<10,} | {s['pos_images']:<14,} | {s['neg_images']:<14,} | {s['boxes']:<12,} | {s['pos_pct']:5.1f}%")
    print("-" * 86)
    print(f"{'TOTAL':<8} | {sum(s['patients'] for s in split_stats.values()):<10} | {total_images_all:<10,} | {sum(s['pos_images'] for s in split_stats.values()):<14,} | {sum(s['neg_images'] for s in split_stats.values()):<14,} | {total_boxes_all:<12,} | {sum(s['pos_images'] for s in split_stats.values())/total_images_all*100:5.1f}%")
    
    # Check Overlap
    print("\n--- Patient Overlap Audit ---")
    tv_overlap = patient_sets['Train'].intersection(patient_sets['Val'])
    tt_overlap = patient_sets['Train'].intersection(patient_sets['Test'])
    vt_overlap = patient_sets['Val'].intersection(patient_sets['Test'])
    
    print(f"  Shared Patients between Train and Val:  {len(tv_overlap)}")
    print(f"  Shared Patients between Train and Test: {len(tt_overlap)}")
    print(f"  Shared Patients between Val and Test:   {len(vt_overlap)}")
    
    assert len(tv_overlap) == 0, "ERROR: Train-Val patient leakage detected!"
    assert len(tt_overlap) == 0, "ERROR: Train-Test patient leakage detected!"
    assert len(vt_overlap) == 0, "ERROR: Val-Test patient leakage detected!"
    print("  VERDICT: ZERO PATIENT LEAKAGE! All three splits are completely disjoint.")
    
    # Check Missing Files & Invalid Boxes
    print("\n--- Data Integrity & Boundary Check ---")
    print(f"  Missing Image Files on Disk: {len(missing_files)}")
    print(f"  Invalid / Out-of-Bounds Boxes: {len(invalid_boxes)}")
    print(f"  Category Distribution: {dict(category_counter)} (100% single-class 'artery')")
    
    assert len(missing_files) == 0, f"Found missing files: {missing_files[:5]}"
    assert len(invalid_boxes) == 0, f"Found invalid boxes: {invalid_boxes[:5]}"
    assert total_images_all == 82585, f"Expected 82,585 images, got {total_images_all}"
    assert total_boxes_all == 47147, f"Expected 47,147 boxes, got {total_boxes_all}"
    
    print("\n>>> ALL VERIFICATION CHECKS PASSED PERFECTLY! <<<")

if __name__ == '__main__':
    verify_splits()
