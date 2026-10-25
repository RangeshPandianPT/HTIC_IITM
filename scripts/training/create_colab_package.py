import os
import zipfile
import time

def make_archive():
    zip_filename = "htic_coco_dataset.zip"
    print(f"Packaging dataset into '{zip_filename}'...")
    t0 = time.time()
    
    # We include:
    # 1. annotations/ (instances_train.json, instances_val.json)
    # 2. images/ (train, val, test)
    # 3. Epoch 1 checkpoint: D-FINE/output/dfine_hgnetv2_n_htic/last.pth (optional, for resume)
    
    items_to_zip = [
        ("annotations", "annotations"),
        ("images/train", "images/train"),
        ("images/val", "images/val"),
        ("images/test", "images/test"),
    ]
    
    with zipfile.ZipFile(zip_filename, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
        # Add annotations and images
        for src_dir, arc_prefix in items_to_zip:
            if not os.path.exists(src_dir):
                print(f"Skipping {src_dir} (not found)")
                continue
            print(f"Adding {src_dir} -> {arc_prefix}...")
            count = 0
            for root, _, files in os.walk(src_dir):
                for f in files:
                    full_path = os.path.join(root, f)
                    rel_path = os.path.relpath(full_path, src_dir)
                    arc_path = os.path.join(arc_prefix, rel_path)
                    zf.write(full_path, arc_path)
                    count += 1
            print(f"Added {count} files from {src_dir}")
            
        # Add last.pth if exists
        last_ckpt = "D-FINE/output/dfine_hgnetv2_n_htic/last.pth"
        if os.path.exists(last_ckpt):
            print(f"Adding Epoch 1 checkpoint: {last_ckpt} -> checkpoint/last_epoch1.pth")
            zf.write(last_ckpt, "checkpoint/last_epoch1.pth")
            
    size_mb = os.path.getsize(zip_filename) / (1024 * 1024)
    print(f"Finished '{zip_filename}' in {time.time() - t0:.1f}s. Total size: {size_mb:.2f} MB")

if __name__ == "__main__":
    make_archive()
