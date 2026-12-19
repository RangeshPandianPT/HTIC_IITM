# DEIMv2 — Ready-to-Train Artery Detection Workspace

Dedicated workspace for training [**Intellindust-AI-Lab/DEIMv2**](https://github.com/Intellindust-AI-Lab/DEIMv2.git) on the shared **HTIC Patient-Independent Ultrasound Artery Dataset** (`num_classes: 1`).

---

## 📁 Folder Structure

```text
models/deimv2/
├── configs/
│   ├── htic_patient_split_dataset.yml      # Shared COCO dataset paths (Train/Val/Test)
│   ├── deimv2_dinov3_s_patient_split.yml   # Ready-to-train 50-epoch DEIMv2-DINOv3-S config
│   └── deimv2_patient_split_template.yml   # Reference config template
├── scripts/
│   ├── setup_deimv2.py                     # Clones DEIMv2, checks CUDA/data, syncs configs
│   └── train_deimv2.py                     # Single/Multi-GPU training & evaluation launcher
├── notebooks/                              # Jupyter / Colab training notebooks
├── outputs/                                # Checkpoints & logs (gitignored)
├── reports/                                # Benchmark metrics & comparison reports
└── README.md
```

---

## 🚀 Step-by-Step Training Guide (On Your High-GPU PC)

### 1. Ensure Shared Dataset Is Present
Transfer `images/` and `annotations/instances_*_patient_split.json` into the repository root (`HTIC_IITM/`), then verify:
```bash
python tests/test_patient_split_integrity.py
```

### 2. Run Automated Setup (Clones DEIMv2 & Syncs Configs)
```bash
python models/deimv2/scripts/setup_deimv2.py --install-deps
```
*(This clones `https://github.com/Intellindust-AI-Lab/DEIMv2.git` into `models/deimv2/DEIMv2/`, installs `requirements.txt`, and copies the HTIC configs into `DEIMv2/configs/`.)*

### 3. Dry-Run Check (Verify Command Before Training)
```bash
python models/deimv2/scripts/train_deimv2.py --variant dinov3_s --epochs 50 --batch-size 16 --dry-run
```

### 4. Start Training (25–50 Epochs)
* **Single GPU (e.g., RTX 3090 / 4090, 24 GB VRAM):**
  ```bash
  python models/deimv2/scripts/train_deimv2.py --variant dinov3_s --epochs 50 --batch-size 16 --num-workers 4
  ```
* **Multi-GPU (e.g., 2× or 4× GPUs via `torchrun`):**
  ```bash
  python models/deimv2/scripts/train_deimv2.py --variant dinov3_s --epochs 50 --batch-size 32 --gpus 2
  ```
* **Fine-Tune from Pretrained COCO Weights (`-t`):**
  ```bash
  python models/deimv2/scripts/train_deimv2.py --variant dinov3_s --epochs 35 --batch-size 16 -t path/to/deimv2_dinov3_s_coco.pth
  ```
* **Resume Interrupted Run (`-r`):**
  ```bash
  python models/deimv2/scripts/train_deimv2.py --variant dinov3_s --epochs 50 --batch-size 16 -r models/deimv2/outputs/deimv2_dinov3_s_50ep/last.pth
  ```

### 5. Post-Training Evaluation
```bash
python models/deimv2/scripts/train_deimv2.py --variant dinov3_s --test-only -r models/deimv2/outputs/deimv2_dinov3_s_50ep/best_stg1.pth
```

---

## 📊 Benchmark Target (vs. D-FINE Nano 10-Epoch Baseline)
Record your DEIMv2 validation/test metrics in `models/deimv2/reports/` to compare directly against **D-FINE Nano** (`70.97%` Val mAP@50:95, `87.00%` Val mAP@50, `97.73%` Recall).
  