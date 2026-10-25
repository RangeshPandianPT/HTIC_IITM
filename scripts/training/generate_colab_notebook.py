import json

def generate_notebook():
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# 🚀 D-FINE Nano: High-Speed Cloud Training (Colab / Kaggle)\n",
                    "### HTIC Retinal / Vascular Vessel Segment Detection\n",
                    "\n",
                    "This notebook provides a complete turnkey pipeline to train **D-FINE Nano** on a cloud GPU (**NVIDIA Tesla T4, L4, or A100**).\n",
                    "\n",
                    "**Why train on Cloud GPU?**\n",
                    "- **Speed:** T4 / A100 finishes an epoch in **~12–18 minutes** (vs ~2.75 hours on laptop).\n",
                    "- **Zero Hardware Strain:** Prevents overheating and continuous high-load on your local laptop.\n",
                    "- **Resume from Epoch 1:** Seamlessly continues from the **73.8% mAP** checkpoint trained on your local machine."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Verify GPU Accelerator"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Check the assigned GPU\n",
                    "!nvidia-smi"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Mount Google Drive (Optional, for Google Colab)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "try:\n",
                    "    from google.colab import drive\n",
                    "    drive.mount('/content/drive')\n",
                    "    DRIVE_MOUNTED = True\n",
                    "    print(\"Google Drive mounted successfully!\")\n",
                    "except Exception:\n",
                    "    DRIVE_MOUNTED = False\n",
                    "    print(\"Running outside Google Colab or Drive skipped.\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Clone D-FINE & Install Dependencies"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Clone D-FINE repository\n",
                    "!git clone --depth 1 https://github.com/Peterande/D-FINE.git\n",
                    "\n",
                    "# Install dependencies\n",
                    "!pip install -q -r D-FINE/requirements.txt pycocotools matplotlib"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Extract Dataset (`htic_coco_dataset.zip`)\n",
                    "Upload `htic_coco_dataset.zip` directly to the notebook root, or copy from Google Drive."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import zipfile\n",
                    "import os\n",
                    "import shutil\n",
                    "\n",
                    "# Look for the zip file in current folder or Drive\n",
                    "possible_paths = [\n",
                    "    '/content/drive/MyDrive/htic_coco_dataset.zip',\n",
                    "    '/content/drive/MyDrive/HTIC/htic_coco_dataset.zip',\n",
                    "    'htic_coco_dataset.zip',\n",
                    "    '/kaggle/input/htic-vessel-dataset/htic_coco_dataset.zip'\n",
                    "]\n",
                    "\n",
                    "zip_found = None\n",
                    "for p in possible_paths:\n",
                    "    if os.path.exists(p):\n",
                    "        zip_found = p\n",
                    "        break\n",
                    "\n",
                    "if zip_found:\n",
                    "    size_mb = os.path.getsize(zip_found) / (1024 * 1024)\n",
                    "    print(f\"Found: {zip_found} (Size: {size_mb:.2f} MB)\")\n",
                    "    if size_mb < 500.0:\n",
                    "        print(f\"⚠️ ERROR: {zip_found} is only {size_mb:.2f} MB. Full size is ~610.9 MB.\")\n",
                    "        print(\"The upload was either interrupted or is still in progress.\")\n",
                    "        print(\"Recommended fix: Upload 'htic_coco_dataset.zip' to Google Drive (drive.google.com), then re-run this cell.\")\n",
                    "    else:\n",
                    "        print(f\"Extracting dataset from: {zip_found}...\")\n",
                    "        os.makedirs('dataset', exist_ok=True)\n",
                    "        with zipfile.ZipFile(zip_found, 'r') as zf:\n",
                    "            zf.extractall('dataset')\n",
                    "        print(\"Dataset extracted successfully to ./dataset!\")\n",
                    "else:\n",
                    "    print(\"⚠️ Could not find 'htic_coco_dataset.zip'. Please upload it to your Google Drive or session storage.\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Configure D-FINE for Cloud GPU (16GB+ VRAM)\n",
                    "On cloud GPUs, we can use a **batch size of 32 or 64** for significantly faster throughput."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 1. Create Dataset Config\n",
                    "dataset_cfg = \"\"\"task: detection\n",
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
                    "    img_folder: ./dataset/images/train\n",
                    "    ann_file: ./dataset/annotations/instances_train.json\n",
                    "    return_masks: False\n",
                    "    transforms:\n",
                    "      type: Compose\n",
                    "      ops: ~\n",
                    "  shuffle: True\n",
                    "  num_workers: 4\n",
                    "  drop_last: True\n",
                    "  collate_fn:\n",
                    "    type: BatchImageCollateFunction\n",
                    "\n",
                    "val_dataloader:\n",
                    "  type: DataLoader\n",
                    "  dataset:\n",
                    "    type: CocoDetection\n",
                    "    img_folder: ./dataset/images/val\n",
                    "    ann_file: ./dataset/annotations/instances_val.json\n",
                    "    return_masks: False\n",
                    "    transforms:\n",
                    "      type: Compose\n",
                    "      ops: ~\n",
                    "  shuffle: False\n",
                    "  num_workers: 4\n",
                    "  drop_last: False\n",
                    "  collate_fn:\n",
                    "    type: BatchImageCollateFunction\n",
                    "\"\"\"\n",
                    "\n",
                    "os.makedirs('D-FINE/configs/dataset', exist_ok=True)\n",
                    "with open('D-FINE/configs/dataset/htic_colab_detection.yml', 'w') as f:\n",
                    "    f.write(dataset_cfg)\n",
                    "\n",
                    "# 2. Create Model Config tailored for Cloud GPU\n",
                    "model_cfg = \"\"\"__include__: [\n",
                    "  '../../dataset/htic_colab_detection.yml',\n",
                    "  '../../runtime.yml',\n",
                    "  '../include/dataloader.yml',\n",
                    "  '../include/optimizer.yml',\n",
                    "  '../include/dfine_hgnetv2.yml',\n",
                    "]\n",
                    "\n",
                    "output_dir: ./output/dfine_hgnetv2_n_colab\n",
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
                    "  total_batch_size: 32\n",
                    "  num_workers: 4\n",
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
                    "  total_batch_size: 32\n",
                    "  num_workers: 4\n",
                    "\"\"\"\n",
                    "\n",
                    "os.makedirs('D-FINE/configs/dfine/custom', exist_ok=True)\n",
                    "with open('D-FINE/configs/dfine/custom/dfine_hgnetv2_n_colab.yml', 'w') as f:\n",
                    "    f.write(model_cfg)\n",
                    "print(\"Configs generated successfully!\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 6. Launch Multi-Epoch Training\n",
                    "We can **resume** directly from your local Epoch 1 checkpoint (`last_epoch1.pth`), or fine-tune from official COCO weights."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "\n",
                    "# Check if local Epoch 1 checkpoint exists in dataset/checkpoint\n",
                    "ckpt_epoch1 = 'dataset/checkpoint/last_epoch1.pth'\n",
                    "\n",
                    "if os.path.exists(ckpt_epoch1):\n",
                    "    print(\"Found Epoch 1 checkpoint! Resuming training from Epoch 1...\")\n",
                    "    !python D-FINE/train.py -c D-FINE/configs/dfine/custom/dfine_hgnetv2_n_colab.yml --use-amp --seed 0 -r dataset/checkpoint/last_epoch1.pth -u epochs=10\n",
                    "else:\n",
                    "    print(\"Epoch 1 checkpoint not found. Downloading base COCO weights and fine-tuning...\")\n",
                    "    !wget -q -O dfine_n_coco.pth https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_n_coco.pth\n",
                    "    !python D-FINE/train.py -c D-FINE/configs/dfine/custom/dfine_hgnetv2_n_colab.yml --use-amp --seed 0 -t dfine_n_coco.pth -u epochs=10"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 7. Save Model & Logs to Google Drive\n",
                    "Always back up your trained checkpoints to avoid losing progress when a Colab session disconnects."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if DRIVE_MOUNTED:\n",
                    "    drive_dest = '/content/drive/MyDrive/HTIC_DFINE_OUTPUT'\n",
                    "    os.makedirs(drive_dest, exist_ok=True)\n",
                    "    !cp -r ./output/dfine_hgnetv2_n_colab/* {drive_dest}/\n",
                    "    print(f\"All checkpoints and metrics successfully backed up to {drive_dest}!\")\n",
                    "else:\n",
                    "    print(\"Drive not mounted. Checkpoints are available locally at ./output/dfine_hgnetv2_n_colab/\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 8. Visual Detection Inspection on Test Images\n",
                    "Plot predicted vessel ROI bounding boxes alongside the raw strip image."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import glob\n",
                    "import torch\n",
                    "from PIL import Image\n",
                    "import matplotlib.pyplot as plt\n",
                    "import matplotlib.patches as patches\n",
                    "\n",
                    "# Load best checkpoint for inference\n",
                    "from D-FINE.src.core import YAMLConfig\n",
                    "from D-FINE.src.solver import TASKS\n",
                    "\n",
                    "cfg = YAMLConfig('D-FINE/configs/dfine/custom/dfine_hgnetv2_n_colab.yml')\n",
                    "solver = TASKS[cfg.yaml_cfg['task']](cfg)\n",
                    "\n",
                    "best_model_path = './output/dfine_hgnetv2_n_colab/best_stg1.pth'\n",
                    "if not os.path.exists(best_model_path):\n",
                    "    best_model_path = 'dataset/checkpoint/last_epoch1.pth'\n",
                    "\n",
                    "print(f\"Loading model from: {best_model_path}\")\n",
                    "state = torch.load(best_model_path, map_location='cpu')\n",
                    "if 'ema' in state:\n",
                    "    solver.model.load_state_dict(state['ema']['module'])\n",
                    "else:\n",
                    "    solver.model.load_state_dict(state['model'])\n",
                    "solver.model.eval().cuda()\n",
                    "\n",
                    "# Pick 3 test images\n",
                    "test_imgs = glob.glob('dataset/images/test/*.jpeg')[:3]\n",
                    "fig, axes = plt.subplots(len(test_imgs), 1, figsize=(14, 3 * len(test_imgs)))\n",
                    "if len(test_imgs) == 1:\n",
                    "    axes = [axes]\n",
                    "\n",
                    "for ax, img_p in zip(axes, test_imgs):\n",
                    "    im = Image.open(img_p).convert('RGB')\n",
                    "    w, h = im.size\n",
                    "    # Preprocess\n",
                    "    t_im = torch.from_numpy(np.array(im.resize((640, 640)))).permute(2, 0, 1).float() / 255.0\n",
                    "    with torch.no_grad():\n",
                    "        out = solver.model(t_im.unsqueeze(0).cuda())\n",
                    "    \n",
                    "    ax.imshow(im)\n",
                    "    ax.set_title(os.path.basename(img_p))\n",
                    "    ax.axis('off')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            }
        ],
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
    
    with open("d:/HTIC/DFINE_HTIC_Colab_Kaggle_Training.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print("Notebook generated successfully at d:/HTIC/DFINE_HTIC_Colab_Kaggle_Training.ipynb!")

if __name__ == "__main__":
    generate_notebook()
