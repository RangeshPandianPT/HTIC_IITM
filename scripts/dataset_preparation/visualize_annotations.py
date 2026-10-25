"""
visualize_annotations.py
Visualizes representative ground-truth artery annotations from the HTIC dataset.
"""

import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

def visualize_samples(ann_json, img_dir, output_path, num_samples=6):
    with open(ann_json, 'r') as f:
        data = json.load(f)
        
    img_map = {img['id']: img for img in data['images']}
    anns_by_img = {}
    for ann in data['annotations']:
        img_id = ann['image_id']
        if img_id not in anns_by_img:
            anns_by_img[img_id] = []
        anns_by_img[img_id].append(ann)
        
    # Pick first few annotated images
    annotated_img_ids = list(anns_by_img.keys())[:num_samples]
    
    fig, axes = plt.subplots(num_samples, 1, figsize=(14, num_samples * 2.2))
    if num_samples == 1:
        axes = [axes]
        
    for idx, img_id in enumerate(annotated_img_ids):
        img_info = img_map[img_id]
        file_name = img_info['file_name']
        img_path = os.path.join(img_dir, file_name)
        
        ax = axes[idx]
        if os.path.exists(img_path):
            img = Image.open(img_path).convert('RGB')
            ax.imshow(img)
            
            for ann in anns_by_img[img_id]:
                bbox = ann['bbox'] # [x_min, y_min, w, h]
                x_min, y_min, w, h = bbox
                rect = patches.Rectangle((x_min, y_min), w, h, linewidth=2, edgecolor='lime', facecolor='none')
                ax.add_patch(rect)
                ax.text(x_min, max(0, y_min - 5), f"Artery ({w:.0f}x{h:.0f})", color='lime', fontsize=10, 
                        weight='bold', bbox=dict(facecolor='black', alpha=0.6, pad=1, edgecolor='none'))
                
            ax.set_title(f"Image ID: {img_id} | {file_name} | {len(anns_by_img[img_id])} Artery Box(es)", fontsize=11, loc='left')
        else:
            ax.text(0.5, 0.5, f"Image not found: {img_path}", ha='center')
            
        ax.set_xlim(0, 1024)
        ax.set_ylim(128, 0)
        ax.axis('off')
        
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Visualization successfully saved to: {output_path}")

if __name__ == '__main__':
    workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    visualize_samples(
        os.path.join(workspace_root, 'annotations', 'instances_val_patient_split.json'),
        os.path.join(workspace_root, 'images', 'val'),
        os.path.join(workspace_root, 'Output', 'visualizations', 'ground_truth_arteries_val.png')
    )
    visualize_samples(
        os.path.join(workspace_root, 'annotations', 'instances_train_patient_split.json'),
        os.path.join(workspace_root, 'images', 'train'),
        os.path.join(workspace_root, 'Output', 'visualizations', 'ground_truth_arteries_train.png')
    )
