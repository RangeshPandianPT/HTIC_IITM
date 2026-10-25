import os
import glob
import json
import time

def convert_split(img_dir, label_dir, output_json, img_w=1024, img_h=128):
    print(f"Starting conversion for: {img_dir} -> {output_json}")
    t0 = time.time()
    
    img_files = sorted(glob.glob(os.path.join(img_dir, "*.jpeg")) + glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(os.path.join(img_dir, "*.png")))
    
    categories = [{"id": 0, "name": "artery", "supercategory": "vessel"}]
    images = []
    annotations = []
    
    ann_id = 1
    for img_id, img_path in enumerate(img_files, 1):
        file_name = os.path.basename(img_path)
        base = os.path.splitext(file_name)[0]
        
        images.append({
            "id": img_id,
            "file_name": file_name,
            "width": img_w,
            "height": img_h
        })
        
        txt_path = os.path.join(label_dir, base + ".txt")
        if os.path.exists(txt_path):
            with open(txt_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(float(parts[0]))
                        xc = float(parts[1])
                        yc = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])
                        
                        bw = w * img_w
                        bh = h * img_h
                        x_min = max(0.0, (xc - w / 2.0) * img_w)
                        y_min = max(0.0, (yc - h / 2.0) * img_h)
                        
                        # Clip to image boundaries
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
    
    print(f"Writing {len(images)} images and {len(annotations)} annotations to {output_json}...")
    with open(output_json, "w") as f:
        json.dump(coco_dict, f)
        
    print(f"Saved {output_json} in {time.time() - t0:.2f}s")

if __name__ == "__main__":
    workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    # Convert Val first
    convert_split(
        os.path.join(workspace_root, "images", "val"),
        os.path.join(workspace_root, "txt_labels", "val"),
        os.path.join(workspace_root, "annotations", "instances_val.json")
    )
    # Convert Train
    convert_split(
        os.path.join(workspace_root, "images", "train"),
        os.path.join(workspace_root, "txt_labels", "train"),
        os.path.join(workspace_root, "annotations", "instances_train.json")
    )
    # Convert Test
    test_img = os.path.join(workspace_root, "images", "test")
    if os.path.exists(test_img):
        convert_split(
            test_img,
            os.path.join(workspace_root, "txt_labels", "test"),
            os.path.join(workspace_root, "annotations", "instances_test.json")
        )
