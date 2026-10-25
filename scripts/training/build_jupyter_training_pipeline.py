"""
build_jupyter_training_pipeline.py
Generates a complete, turnkey Jupyter Notebook:
'HTIC_DFINE_Patient_Split_Training_RTX4090.ipynb'
Covering the exact track:
1. Environment & RTX 4090 verification
2. D-FINE setup & backbone download
3. Dataset scanning (images + txt_labels) & patient-independent split (190/24/24)
4. COCO annotation generation (zero patient leakage)
5. D-FINE config generation tuned for RTX 4090 (24GB VRAM)
6. Training from first (Epoch 0 -> 10) with fine-tuning & live output streaming
7. Metric tracking & loss/mAP visualization
8. Test set evaluation & visual inference
"""

import json
import os

def create_notebook():
    cells = []

    # -------------------------------------------------------------
    # CELL 1: Header
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# D-FINE Nano: Turnkey Training Pipeline on NVIDIA RTX 4090\n",
            "### HTIC Retinal / Vascular Artery Detection (Patient-Independent Split)\n",
            "\n",
            "This notebook guides you through the entire end-to-end pipeline on your **NVIDIA GeForce RTX 4090 (24GB VRAM)**:\n",
            "1. **Hardware Verification:** RTX 4090 GPU & CUDA environment check.\n",
            "2. **D-FINE Setup:** Clone / verify D-FINE repository and pretrained backbone weights (`dfine_n_coco.pth`).\n",
            "3. **Patient-Independent Split:** Parse `images` and `txt_labels`, extract 238 unique patients, and build zero-leakage splits (**190 Train, 24 Val, 24 Test**).\n",
            "4. **COCO Annotations Generation:** Generate COCO JSONs (`instances_train_patient_split.json`, `instances_val_patient_split.json`, `instances_test_patient_split.json`).\n",
            "5. **RTX 4090 Optimized Configuration:** High-throughput batch size (`batch_size=16` or `32`), mixed precision (AMP).\n",
            "6. **Training From Scratch / Pretrained Backbone:** Launch D-FINE Nano fine-tuning from Epoch 0 with live progress streaming.\n",
            "7. **Live Metric Tracking & Curves:** Parse `log.txt`, plot Loss & mAP progression across epochs.\n",
            "8. **Inference & Visual Inspection:** Load best checkpoint (`best_stg1.pth`) and visualize predictions on unseen test patients."
        ]
    })

    # -------------------------------------------------------------
    # CELL 2: Step 1 Title
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "--- \n",
            "## 1. Verify GPU Accelerator (RTX 4090 24GB)"
        ]
    })

    # -------------------------------------------------------------
    # CELL 3: Step 1 Code
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "!nvidia-smi\n",
            "\n",
            "import torch\n",
            "print(\"=\" * 60)\n",
            "print(f\"PyTorch Version: {torch.__version__}\")\n",
            "print(f\"CUDA Available:  {torch.cuda.is_available()}\")\n",
            "if torch.cuda.is_available():\n",
            "    gpu_name = torch.cuda.get_device_name(0)\n",
            "    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)\n",
            "    print(f\"GPU Device:      {gpu_name}\")\n",
            "    print(f\"Total VRAM:      {vram_gb:.2f} GB\")\n",
            "    print(f\"Compute Cap:     {torch.cuda.get_device_capability(0)}\")\n",
            "print(\"=\" * 60)"
        ]
    })

    # -------------------------------------------------------------
    # CELL 4: Step 2 Title
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "--- \n",
            "## 2. Setup D-FINE & Install Dependencies\n",
            "Clones the official D-FINE repository (if not already present) and downloads the initial pretrained weights (`dfine_n_coco.pth`)."
        ]
    })

    # -------------------------------------------------------------
    # CELL 5: Step 2 Code
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import urllib.request\n",
            "\n",
            "# 1. Clone D-FINE if not already cloned\n",
            "if not os.path.exists('D-FINE'):\n",
            "    print(\"Cloning D-FINE repository...\")\n",
            "    !git clone --depth 1 https://github.com/Peterande/D-FINE.git\n",
            "else:\n",
            "    print(\"D-FINE repository directory already exists.\")\n",
            "\n",
            "# 2. Install requirements\n",
            "print(\"Installing dependencies...\")\n",
            "!pip install -q pycocotools timm torchvision scipy onnx matplotlib pyyaml pandas opencv-python\n",
            "\n",
            "# 3. Download pretrained D-FINE Nano COCO weights (15 MB)\n",
            "pretrained_weight_path = \"dfine_n_coco.pth\"\n",
            "if not os.path.exists(pretrained_weight_path):\n",
            "    print(\"Downloading pretrained backbone: dfine_n_coco.pth...\")\n",
            "    url = \"https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_n_coco.pth\"\n",
            "    try:\n",
            "        urllib.request.urlretrieve(url, pretrained_weight_path)\n",
            "        print(f\"Downloaded successfully: {pretrained_weight_path} ({os.path.getsize(pretrained_weight_path)/(1024*1024):.1f} MB)\")\n",
            "    except Exception as e:\n",
            "        print(f\"Warning: Could not auto-download ({e}). You can also download it from {url}\")\n",
            "else:\n",
            "    print(f\"Pretrained backbone already present: {pretrained_weight_path} ({os.path.getsize(pretrained_weight_path)/(1024*1024):.1f} MB)\")"
        ]
    })

    # -------------------------------------------------------------
    # CELL 6: Step 3 Title
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "--- \n",
            "## 3. Dataset Ingestion & Patient-Independent Split\n",
            "### Why Patient-Independent Split?\n",
            "Retinal / vascular datasets have multiple frames taken from the same eye / subject.\n",
            "If frames from the same patient are mixed across Train and Validation, the model memorizes patient vascular geometry, leading to **severe clinical overfitting**.\n",
            "\n",
            "Our split guarantees:\n",
            "- **Train:** 190 unique patients (~65,800 images)\n",
            "- **Val:** 24 unique patients (~8,300 images)\n",
            "- **Test:** 24 unique patients (~8,300 images)\n",
            "- **Mutual Exclusivity:** Exact 0% patient overlap ($Train \\cap Val = \\emptyset$, $Train \\cap Test = \\emptyset$, $Val \\cap Test = \\emptyset$)."
        ]
    })

    # -------------------------------------------------------------
    # CELL 7: Step 3 Code
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import re\n",
            "import json\n",
            "import random\n",
            "from collections import defaultdict\n",
            "\n",
            "def build_patient_split(seed=42):\n",
            "    random.seed(seed)\n",
            "    pattern = re.compile(r'^([^_]+)_([^_]+)_(.*?)_Lid_(\\d+)_Gid_(\\d+)$')\n",
            "    \n",
            "    # Discover folders: check both subfolders (train/val/test) and flat directory\n",
            "    img_dirs = []\n",
            "    for s in ['train', 'val', 'test']:\n",
            "        p = os.path.join('images', s)\n",
            "        l = os.path.join('txt_labels', s)\n",
            "        if os.path.exists(p):\n",
            "            img_dirs.append((s, p, l))\n",
            "            \n",
            "    if os.path.exists('images'):\n",
            "        flat_files = [f for f in os.listdir('images') if f.lower().endswith(('.jpeg', '.jpg', '.png'))]\n",
            "        if flat_files:\n",
            "            img_dirs.append(('', 'images', 'txt_labels'))\n",
            "            \n",
            "    print(f\"Scanning image directories: {[d[1] for d in img_dirs]}\")\n",
            "    \n",
            "    patient_records = defaultdict(list)\n",
            "    total_scanned = 0\n",
            "    total_boxes = 0\n",
            "    \n",
            "    for split_tag, img_dir, lbl_dir in img_dirs:\n",
            "        if not os.path.exists(img_dir):\n",
            "            continue\n",
            "        for f in sorted(os.listdir(img_dir)):\n",
            "            if not f.lower().endswith(('.jpeg', '.jpg', '.png')):\n",
            "                continue\n",
            "            base = os.path.splitext(f)[0]\n",
            "            m = pattern.match(base.strip())\n",
            "            if m:\n",
            "                subj = m.group(1).strip()\n",
            "            else:\n",
            "                subj = base.split('_')[0].strip()\n",
            "                \n",
            "            total_scanned += 1\n",
            "            \n",
            "            # Parse YOLO labels (format: class_id xc yc w h)\n",
            "            boxes = []\n",
            "            txt_path = os.path.join(lbl_dir, base + '.txt')\n",
            "            if os.path.exists(txt_path):\n",
            "                with open(txt_path, 'r') as fp:\n",
            "                    for line in fp:\n",
            "                        parts = line.strip().split()\n",
            "                        if len(parts) >= 5:\n",
            "                            cls_id = int(float(parts[0]))\n",
            "                            xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])\n",
            "                            boxes.append((cls_id, xc, yc, w, h))\n",
            "                            total_boxes += 1\n",
            "            \n",
            "            rel_path = f\"{split_tag}/{f}\" if split_tag else f\n",
            "            patient_records[subj].append({\n",
            "                'rel_path': rel_path,\n",
            "                'file_name': f,\n",
            "                'base': base,\n",
            "                'boxes': boxes\n",
            "            })\n",
            "            \n",
            "    unique_patients = sorted(list(patient_records.keys()))\n",
            "    print(f\"\\nTotal unique patients discovered: {len(unique_patients)}\")\n",
            "    print(f\"Total images scanned:           {total_scanned:,}\")\n",
            "    print(f\"Total bounding boxes scanned:   {total_boxes:,}\")\n",
            "    \n",
            "    # Reproducible partition\n",
            "    shuffled_patients = list(unique_patients)\n",
            "    random.shuffle(shuffled_patients)\n",
            "    \n",
            "    n_train = 190\n",
            "    n_val = 24\n",
            "    n_test = len(shuffled_patients) - n_train - n_val\n",
            "    \n",
            "    train_patients = set(shuffled_patients[:n_train])\n",
            "    val_patients = set(shuffled_patients[n_train:n_train + n_val])\n",
            "    test_patients = set(shuffled_patients[n_train + n_val:])\n",
            "    \n",
            "    print(f\"\\nAssigned Patient Counts:\")\n",
            "    print(f\"  * Train Set: {len(train_patients)} patients\")\n",
            "    print(f\"  * Val Set:   {len(val_patients)} patients\")\n",
            "    print(f\"  * Test Set:  {len(test_patients)} patients\")\n",
            "    \n",
            "    # Sanity check: Mutual Exclusivity\n",
            "    assert len(train_patients.intersection(val_patients)) == 0, \"ERROR: Train/Val overlap!\"\n",
            "    assert len(train_patients.intersection(test_patients)) == 0, \"ERROR: Train/Test overlap!\"\n",
            "    assert len(val_patients.intersection(test_patients)) == 0, \"ERROR: Val/Test overlap!\"\n",
            "    print(\"Mutual Exclusivity Verified: ZERO patient leakage across splits.\")\n",
            "    \n",
            "    # 4. Generate COCO JSONs\n",
            "    os.makedirs('annotations', exist_ok=True)\n",
            "    splits_def = {\n",
            "        'train': (train_patients, 'annotations/instances_train_patient_split.json'),\n",
            "        'val':   (val_patients,   'annotations/instances_val_patient_split.json'),\n",
            "        'test':  (test_patients,  'annotations/instances_test_patient_split.json')\n",
            "    }\n",
            "    \n",
            "    categories = [{\"id\": 0, \"name\": \"artery\", \"supercategory\": \"vessel\"}]\n",
            "    img_w, img_h = 1024, 128\n",
            "    \n",
            "    stats = {}\n",
            "    for sname, (pset, out_json) in splits_def.items():\n",
            "        images, annotations = [], []\n",
            "        img_id, ann_id = 1, 1\n",
            "        pos_imgs, neg_imgs, box_count = 0, 0, 0\n",
            "        \n",
            "        for subj in sorted(list(pset)):\n",
            "            for rec in patient_records[subj]:\n",
            "                images.append({\n",
            "                    \"id\": img_id,\n",
            "                    \"file_name\": rec['rel_path'],\n",
            "                    \"width\": img_w,\n",
            "                    \"height\": img_h\n",
            "                })\n",
            "                bxs = rec['boxes']\n",
            "                if len(bxs) > 0:\n",
            "                    pos_imgs += 1\n",
            "                    for cid, xc, yc, w, h in bxs:\n",
            "                        bw = w * img_w\n",
            "                        bh = h * img_h\n",
            "                        xmin = max(0.0, (xc - w / 2.0) * img_w)\n",
            "                        ymin = max(0.0, (yc - h / 2.0) * img_h)\n",
            "                        if xmin + bw > img_w:\n",
            "                            bw = img_w - xmin\n",
            "                        if ymin + bh > img_h:\n",
            "                            bh = img_h - ymin\n",
            "                        area = max(0.0, bw * bh)\n",
            "                        annotations.append({\n",
            "                            \"id\": ann_id,\n",
            "                            \"image_id\": img_id,\n",
            "                            \"category_id\": 0,\n",
            "                            \"bbox\": [round(xmin, 2), round(ymin, 2), round(bw, 2), round(bh, 2)],\n",
            "                            \"area\": round(area, 2),\n",
            "                            \"iscrowd\": 0\n",
            "                        })\n",
            "                        ann_id += 1\n",
            "                        box_count += 1\n",
            "                else:\n",
            "                    neg_imgs += 1\n",
            "                img_id += 1\n",
            "                \n",
            "        coco_dict = {\"images\": images, \"annotations\": annotations, \"categories\": categories}\n",
            "        with open(out_json, 'w') as f:\n",
            "            json.dump(coco_dict, f)\n",
            "            \n",
            "        stats[sname] = {\n",
            "            'patients': len(pset),\n",
            "            'images': len(images),\n",
            "            'pos': pos_imgs,\n",
            "            'neg': neg_imgs,\n",
            "            'boxes': box_count,\n",
            "            'file': out_json\n",
            "        }\n",
            "        print(f\"Saved {out_json}: {len(images):,} images ({pos_imgs:,} positive, {neg_imgs:,} background), {box_count:,} boxes.\")\n",
            "        \n",
            "    return stats\n",
            "\n",
            "stats = build_patient_split(seed=42)"
        ]
    })

    # -------------------------------------------------------------
    # CELL 8: Step 4 Title
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "--- \n",
            "## 4. D-FINE Configuration Generation (RTX 4090 Optimized)\n",
            "We generate two YAML configuration files:\n",
            "1. **`htic_patient_split.yml`:** Links to our COCO annotations and image directories.\n",
            "2. **`dfine_hgnetv2_n_patient_split.yml`:** Model architecture with hyperparameters tuned for **RTX 4090 24GB VRAM**:\n",
            "   - `total_batch_size: 16` (or `32` for maximum throughput; ~3–4 min/epoch)\n",
            "   - `num_workers: 0` (clean, deadlock-free on Windows, or toggle to 4)\n",
            "   - AdamW optimizer with cosine learning rate schedule\n",
            "   - Class count: `1` (`artery`)"
        ]
    })

    # -------------------------------------------------------------
    # CELL 9: Step 4 Code
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "root_dir = os.path.abspath('.').replace('\\\\', '/')\n",
            "print(f\"Project Root Directory: {root_dir}\")\n",
            "\n",
            "# 1. Create Dataset YAML\n",
            "dataset_yaml_content = f\"\"\"task: detection\n",
            "\n",
            "evaluator:\n",
            "  type: CocoEvaluator\n",
            "  iou_types: ['bbox', ]\n",
            "\n",
            "num_classes: 1\n",
            "remap_mscoco_category: False\n",
            "\n",
            "train_dataloader:\n",
            "  type: DataLoader\n",
            "  dataset:\n",
            "    type: CocoDetection\n",
            "    img_folder: {root_dir}/images\n",
            "    ann_file: {root_dir}/annotations/instances_train_patient_split.json\n",
            "    return_masks: False\n",
            "    transforms:\n",
            "      type: Compose\n",
            "      ops: ~\n",
            "  shuffle: True\n",
            "  num_workers: 0\n",
            "  drop_last: True\n",
            "  collate_fn:\n",
            "    type: BatchImageCollateFunction\n",
            "\n",
            "val_dataloader:\n",
            "  type: DataLoader\n",
            "  dataset:\n",
            "    type: CocoDetection\n",
            "    img_folder: {root_dir}/images\n",
            "    ann_file: {root_dir}/annotations/instances_val_patient_split.json\n",
            "    return_masks: False\n",
            "    transforms:\n",
            "      type: Compose\n",
            "      ops: ~\n",
            "  shuffle: False\n",
            "  num_workers: 0\n",
            "  drop_last: False\n",
            "  collate_fn:\n",
            "    type: BatchImageCollateFunction\n",
            "\n",
            "test_dataloader:\n",
            "  type: DataLoader\n",
            "  dataset:\n",
            "    type: CocoDetection\n",
            "    img_folder: {root_dir}/images\n",
            "    ann_file: {root_dir}/annotations/instances_test_patient_split.json\n",
            "    return_masks: False\n",
            "    transforms:\n",
            "      type: Compose\n",
            "      ops: ~\n",
            "  shuffle: False\n",
            "  num_workers: 0\n",
            "  drop_last: False\n",
            "  collate_fn:\n",
            "    type: BatchImageCollateFunction\n",
            "\"\"\"\n",
            "\n",
            "os.makedirs('D-FINE/configs/dataset', exist_ok=True)\n",
            "dataset_cfg_path = 'D-FINE/configs/dataset/htic_patient_split.yml'\n",
            "with open(dataset_cfg_path, 'w', encoding='utf-8') as f:\n",
            "    f.write(dataset_yaml_content)\n",
            "print(f\"Saved: {dataset_cfg_path}\")\n",
            "\n",
            "# 2. Create Model Config YAML (Tuned for RTX 4090)\n",
            "model_yaml_content = f\"\"\"__include__: [\n",
            "  '../../dataset/htic_patient_split.yml',\n",
            "  '../../runtime.yml',\n",
            "  '../include/dataloader.yml',\n",
            "  '../include/optimizer.yml',\n",
            "  '../include/dfine_hgnetv2.yml',\n",
            "]\n",
            "\n",
            "output_dir: {root_dir}/output/dfine_hgnetv2_n_patient_split\n",
            "print_freq: 50\n",
            "sync_bn: False\n",
            "\n",
            "DFINE:\n",
            "  backbone: HGNetv2\n",
            "\n",
            "HGNetv2:\n",
            "  name: 'B0'\n",
            "  return_idx: [2, 3]\n",
            "  freeze_at: -1\n",
            "  freeze_norm: False\n",
            "  use_lab: True\n",
            "  pretrained: False\n",
            "\n",
            "HybridEncoder:\n",
            "  in_channels: [512, 1024]\n",
            "  feat_strides: [16, 32]\n",
            "  hidden_dim: 128\n",
            "  use_encoder_idx: [1]\n",
            "  dim_feedforward: 512\n",
            "  expansion: 0.34\n",
            "  depth_mult: 0.5\n",
            "\n",
            "DFINETransformer:\n",
            "  feat_channels: [128, 128]\n",
            "  feat_strides: [16, 32]\n",
            "  hidden_dim: 128\n",
            "  dim_feedforward: 512\n",
            "  num_levels: 2\n",
            "  num_layers: 3\n",
            "  eval_idx: -1\n",
            "  num_points: [6, 6]\n",
            "\n",
            "optimizer:\n",
            "  type: AdamW\n",
            "  params:\n",
            "    - params: '^(?=.*backbone)(?!.*norm|bn).*$'\n",
            "      lr: 0.0004\n",
            "    - params: '^(?=.*backbone)(?=.*norm|bn).*$'\n",
            "      lr: 0.0004\n",
            "      weight_decay: 0.\n",
            "    - params: '^(?=.*(?:encoder|decoder))(?=.*(?:norm|bn|bias)).*$'\n",
            "      weight_decay: 0.\n",
            "  lr: 0.0008\n",
            "  betas: [0.9, 0.999]\n",
            "  weight_decay: 0.0001\n",
            "\n",
            "epochs: 10\n",
            "train_dataloader:\n",
            "  total_batch_size: 16  # High-throughput batch size on RTX 4090 (24GB VRAM)\n",
            "  num_workers: 0        # 0 is safe on Windows; can set to 2 or 4 for multi-core\n",
            "  dataset:\n",
            "    transforms:\n",
            "      policy:\n",
            "        epoch: 9\n",
            "  collate_fn:\n",
            "    stop_epoch: 9\n",
            "    ema_restart_decay: 0.9999\n",
            "    base_size_repeat: ~\n",
            "\n",
            "val_dataloader:\n",
            "  total_batch_size: 16\n",
            "  num_workers: 0\n",
            "\"\"\"\n",
            "\n",
            "os.makedirs('D-FINE/configs/dfine/custom', exist_ok=True)\n",
            "model_cfg_path = 'D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml'\n",
            "with open(model_cfg_path, 'w', encoding='utf-8') as f:\n",
            "    f.write(model_yaml_content)\n",
            "print(f\"Saved: {model_cfg_path}\")"
        ]
    })

    # -------------------------------------------------------------
    # CELL 10: Step 5 Title
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "--- \n",
            "## 5. Train Model From Scratch (Epoch 0 onwards)\n",
            "Launches D-FINE Nano fine-tuning:\n",
            "- `-c configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml`\n",
            "- `--use-amp` (Automatic Mixed Precision: FP16/BF16 tensor cores for ultra-fast throughput on RTX 4090)\n",
            "- `--seed 0` (Reproducible training seed)\n",
            "- `-t dfine_n_coco.pth` (Loads pretrained HGNetv2 backbone & automatically adapts detection head for 1 class)\n",
            "- `-u epochs=10` (Target total epochs)\n",
            "\n",
            "> **Tip for Resuming:** If training was ever interrupted and you want to resume from checkpoint, the script automatically detects `last.pth` and switches `-t` to `-r output/dfine_hgnetv2_n_patient_split/last.pth`."
        ]
    })

    # -------------------------------------------------------------
    # CELL 11: Step 5 Code
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import subprocess\n",
            "\n",
            "dfine_dir = os.path.abspath('D-FINE')\n",
            "output_dir = os.path.abspath('output/dfine_hgnetv2_n_patient_split').replace('\\\\', '/')\n",
            "os.makedirs(output_dir, exist_ok=True)\n",
            "\n",
            "config_rel = \"configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml\"\n",
            "pretrained_path = os.path.abspath('dfine_n_coco.pth').replace('\\\\', '/')\n",
            "resume_path = os.path.join(output_dir, 'last.pth')\n",
            "\n",
            "cmd = [\n",
            "    sys.executable,\n",
            "    \"-u\",\n",
            "    \"train.py\",\n",
            "    \"-c\", config_rel,\n",
            "    \"--use-amp\",\n",
            "    \"--seed\", \"0\",\n",
            "]\n",
            "\n",
            "if os.path.exists(resume_path):\n",
            "    print(f\"Found existing checkpoint! Resuming training from: {resume_path}\")\n",
            "    cmd.extend([\"-r\", resume_path])\n",
            "else:\n",
            "    print(f\"Starting training from first with pretrained backbone: {pretrained_path}\")\n",
            "    cmd.extend([\"-t\", pretrained_path])\n",
            "\n",
            "cmd.extend([\"-u\", \"epochs=10\"])\n",
            "\n",
            "print(\"=\" * 75)\n",
            "print(f\"Executing Training Command (cwd: {dfine_dir}):\")\n",
            "print(\" \".join(cmd))\n",
            "print(\"=\" * 75)\n",
            "\n",
            "# Stream output live to the notebook cell\n",
            "proc = subprocess.Popen(\n",
            "    cmd,\n",
            "    cwd=dfine_dir,\n",
            "    stdout=subprocess.PIPE,\n",
            "    stderr=subprocess.STDOUT,\n",
            "    text=True,\n",
            "    bufsize=1\n",
            ")\n",
            "\n",
            "try:\n",
            "    for line in proc.stdout:\n",
            "        print(line, end='', flush=True)\n",
            "    proc.wait()\n",
            "    print(f\"\\nTraining process completed with exit code: {proc.returncode}\")\n",
            "except KeyboardInterrupt:\n",
            "    print(\"\\nTraining interrupted by user. Stopping process...\")\n",
            "    proc.terminate()"
        ]
    })

    # -------------------------------------------------------------
    # CELL 12: Step 6 Title
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "--- \n",
            "## 6. Training Progress & Metric Evaluation Curves\n",
            "Reads the generated `log.txt` from the output directory, extracts training losses and validation COCO metrics per epoch, and plots performance graphs."
        ]
    })

    # -------------------------------------------------------------
    # CELL 13: Step 6 Code
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import json\n",
            "import os\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "\n",
            "log_path = 'output/dfine_hgnetv2_n_patient_split/log.txt'\n",
            "\n",
            "if not os.path.exists(log_path):\n",
            "    print(f\"Log file {log_path} not found yet. Run training cell first.\")\n",
            "else:\n",
            "    records = []\n",
            "    with open(log_path, 'r') as f:\n",
            "        for line in f:\n",
            "            line = line.strip()\n",
            "            if not line:\n",
            "                continue\n",
            "            try:\n",
            "                d = json.loads(line)\n",
            "                ep = d.get('epoch')\n",
            "                tloss = d.get('train_loss', 0.0)\n",
            "                vfl = d.get('train_loss_vfl', 0.0)\n",
            "                bbox = d.get('train_loss_bbox', 0.0)\n",
            "                giou = d.get('train_loss_giou', 0.0)\n",
            "                \n",
            "                eval_m = d.get('test_coco_eval_bbox', [0]*12)\n",
            "                m_50_95 = eval_m[0] * 100.0 if len(eval_m) > 0 else 0.0\n",
            "                m_50 = eval_m[1] * 100.0 if len(eval_m) > 1 else 0.0\n",
            "                m_75 = eval_m[2] * 100.0 if len(eval_m) > 2 else 0.0\n",
            "                ar_100 = eval_m[8] * 100.0 if len(eval_m) > 8 else 0.0\n",
            "                \n",
            "                records.append({\n",
            "                    'Epoch': ep + 1, # Human-friendly 1-based\n",
            "                    'Train Loss': round(tloss, 4),\n",
            "                    'VFL Loss': round(vfl, 4),\n",
            "                    'BBox Loss': round(bbox, 4),\n",
            "                    'GIoU Loss': round(giou, 4),\n",
            "                    'mAP@50 (%)': round(m_50, 2),\n",
            "                    'mAP@50:95 (%)': round(m_50_95, 2),\n",
            "                    'mAP@75 (%)': round(m_75, 2),\n",
            "                    'Recall@100 (%)': round(ar_100, 2)\n",
            "                })\n",
            "            except:\n",
            "                pass\n",
            "                \n",
            "    df = pd.DataFrame(records)\n",
            "    display(df)\n",
            "    \n",
            "    # Plot curves\n",
            "    if len(df) > 0:\n",
            "        plt.figure(figsize=(14, 5))\n",
            "        \n",
            "        # Plot 1: Losses\n",
            "        plt.subplot(1, 2, 1)\n",
            "        plt.plot(df['Epoch'], df['Train Loss'], 'o-', label='Total Loss', color='#e63946', lw=2)\n",
            "        plt.plot(df['Epoch'], df['VFL Loss'], 's--', label='VFL Loss', color='#457b9d')\n",
            "        plt.plot(df['Epoch'], df['BBox Loss'], '^--', label='BBox Loss', color='#2a9d8f')\n",
            "        plt.title('Training Loss Progression', fontsize=12, fontweight='bold')\n",
            "        plt.xlabel('Epoch')\n",
            "        plt.ylabel('Loss')\n",
            "        plt.grid(True, alpha=0.3)\n",
            "        plt.legend()\n",
            "        \n",
            "        # Plot 2: Validation Metrics\n",
            "        plt.subplot(1, 2, 2)\n",
            "        plt.plot(df['Epoch'], df['mAP@50 (%)'], 'o-', label='mAP@50', color='#1d3557', lw=2.5)\n",
            "        plt.plot(df['Epoch'], df['mAP@50:95 (%)'], 's-', label='mAP@50:95', color='#2a9d8f', lw=2)\n",
            "        plt.plot(df['Epoch'], df['Recall@100 (%)'], '^--', label='Recall@100', color='#e76f51', lw=1.5)\n",
            "        plt.title('Validation Accuracy on Unseen Patients', fontsize=12, fontweight='bold')\n",
            "        plt.xlabel('Epoch')\n",
            "        plt.ylabel('Percentage (%)')\n",
            "        plt.grid(True, alpha=0.3)\n",
            "        plt.legend()\n",
            "        \n",
            "        plt.tight_layout()\n",
            "        plt.show()"
        ]
    })

    # -------------------------------------------------------------
    # CELL 14: Step 7 Title
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "--- \n",
            "## 7. Visual Inference on Unseen Test Patients\n",
            "Loads the trained `best_stg1.pth` checkpoint, runs inference on test patients, and displays detection bounding boxes vs ground truth."
        ]
    })

    # -------------------------------------------------------------
    # CELL 15: Step 7 Code
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import json\n",
            "import random\n",
            "import cv2\n",
            "import torch\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "import matplotlib.patches as patches\n",
            "from PIL import Image\n",
            "\n",
            "sys.path.insert(0, os.path.abspath('D-FINE'))\n",
            "from src.core import YAMLConfig\n",
            "\n",
            "test_json = 'annotations/instances_test_patient_split.json'\n",
            "best_ckpt = 'output/dfine_hgnetv2_n_patient_split/best_stg1.pth'\n",
            "if not os.path.exists(best_ckpt):\n",
            "    best_ckpt = 'output/dfine_hgnetv2_n_patient_split/last.pth'\n",
            "\n",
            "config_path = 'D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml'\n",
            "\n",
            "if os.path.exists(test_json) and os.path.exists(best_ckpt):\n",
            "    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
            "    print(f\"Loading model on {device} from: {best_ckpt}\")\n",
            "    cfg = YAMLConfig(config_path)\n",
            "    model = cfg.model.to(device)\n",
            "    ckpt = torch.load(best_ckpt, map_location='cpu')\n",
            "    state_dict = ckpt['ema']['module'] if 'ema' in ckpt else ckpt['model']\n",
            "    model.load_state_dict(state_dict, strict=False)\n",
            "    model.eval()\n",
            "    postprocessor = cfg.postprocessor.to(device)\n",
            "    \n",
            "    with open(test_json, 'r') as f:\n",
            "        coco_test = json.load(f)\n",
            "        \n",
            "    img_to_anns = defaultdict(list)\n",
            "    for a in coco_test['annotations']:\n",
            "        img_to_anns[a['image_id']].append(a['bbox'])\n",
            "        \n",
            "    pos_images = [img for img in coco_test['images'] if len(img_to_anns[img['id']]) > 0]\n",
            "    print(f\"Total Test Images with Arteries: {len(pos_images):,}\")\n",
            "    \n",
            "    if len(pos_images) > 0:\n",
            "        sample_imgs = random.sample(pos_images, min(4, len(pos_images)))\n",
            "        fig, axes = plt.subplots(len(sample_imgs), 1, figsize=(15, 3.2 * len(sample_imgs)))\n",
            "        if len(sample_imgs) == 1:\n",
            "            axes = [axes]\n",
            "            \n",
            "        for idx, s_info in enumerate(sample_imgs):\n",
            "            img_path = os.path.join('images', s_info['file_name'])\n",
            "            pil_img = Image.open(img_path).convert('RGB')\n",
            "            orig_w, orig_h = pil_img.size\n",
            "            \n",
            "            # Preprocess tensor\n",
            "            resized_img = pil_img.resize((1024, 128))\n",
            "            img_tensor = torch.from_numpy(np.array(resized_img)).permute(2, 0, 1).float() / 255.0\n",
            "            img_tensor = img_tensor.unsqueeze(0).to(device)\n",
            "            orig_sizes = torch.tensor([[orig_h, orig_w]], device=device)\n",
            "            \n",
            "            with torch.no_grad():\n",
            "                outputs = model(img_tensor)\n",
            "                results = postprocessor(outputs, orig_sizes)\n",
            "                \n",
            "            res = results[0]\n",
            "            scores = res['scores'].cpu().numpy()\n",
            "            boxes = res['boxes'].cpu().numpy() # [x1, y1, x2, y2]\n",
            "            \n",
            "            # Filter by confidence threshold\n",
            "            conf_mask = scores >= 0.30\n",
            "            pred_boxes = boxes[conf_mask]\n",
            "            pred_scores = scores[conf_mask]\n",
            "            \n",
            "            ax = axes[idx]\n",
            "            ax.imshow(pil_img)\n",
            "            ax.set_title(f\"Unseen Test Patient Sample: {s_info['file_name']} | Detections: {len(pred_boxes)}\", fontsize=10, fontweight='bold')\n",
            "            \n",
            "            # Draw Ground Truth boxes (Green)\n",
            "            for bbox in img_to_anns[s_info['id']]:\n",
            "                x, y, w, h = bbox\n",
            "                rect = patches.Rectangle((x, y), w, h, linewidth=2, edgecolor='#00ff00', facecolor='none')\n",
            "                ax.add_patch(rect)\n",
            "                ax.text(x, max(0, y - 4), 'GT Artery', color='#00ff00', fontsize=8, fontweight='bold',\n",
            "                        bbox=dict(facecolor='black', alpha=0.6, pad=1))\n",
            "                        \n",
            "            # Draw Predicted boxes (Cyan)\n",
            "            for pbox, pscore in zip(pred_boxes, pred_scores):\n",
            "                px1, py1, px2, py2 = pbox\n",
            "                pw, ph = px2 - px1, py2 - py1\n",
            "                prect = patches.Rectangle((px1, py1), pw, ph, linewidth=2, edgecolor='#00ffff', linestyle='--', facecolor='none')\n",
            "                ax.add_patch(prect)\n",
            "                ax.text(px1, min(orig_h - 2, py2 + 10), f\"D-FINE {pscore:.2f}\", color='#00ffff', fontsize=8, fontweight='bold',\n",
            "                        bbox=dict(facecolor='black', alpha=0.6, pad=1))\n",
            "                        \n",
            "            ax.axis('off')\n",
            "        plt.tight_layout()\n",
            "        plt.show()\n",
            "else:\n",
            "    print(\"Checkpoints or test annotations not ready yet. Please train first.\")"
        ]
    })

    # -------------------------------------------------------------
    # CELL 16: Step 8 Title
    # -------------------------------------------------------------
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "--- \n",
            "## 8. Final Checkpoints & Deployment Summary\n",
            "The trained model outputs are saved in `output/dfine_hgnetv2_n_patient_split/`:\n",
            "- **`best_stg1.pth`:** The checkpoint that achieved the highest validation mAP.\n",
            "- **`last.pth`:** The final epoch checkpoint.\n",
            "- **`log.txt`:** Full JSONL metrics log per epoch.\n",
            "\n",
            "You can use `best_stg1.pth` directly for production deployment, inference pipelines, and clinical validation reports!"
        ]
    })

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "provenance": []
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }

    target_path = "d:/HTIC/HTIC_DFINE_Patient_Split_Training_RTX4090.ipynb"
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Jupyter Notebook successfully generated at: {target_path}")

    # Backup / convenience copy as Untitled.ipynb for the user's open tab
    copy_path = "d:/HTIC/Untitled.ipynb"
    with open(copy_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Untitled.ipynb copy updated at: {copy_path}")

if __name__ == "__main__":
    create_notebook()
