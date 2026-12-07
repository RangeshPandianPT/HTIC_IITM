# New PC High-GPU Training & AI Agent Handoff Guide (25–50 Epochs)

This guide provides everything needed to move the **HTIC D-FINE Nano Artery Detection** project to a higher-GPU PC, understand the completed 10-epoch baseline, and train for **25–50 epochs**—either **continuing from the 10-epoch checkpoint** or **starting from scratch**.

It also includes a **ready-to-copy AI Agent Prompt** at the bottom so you can brief an AI assistant on your new PC in one paste.

---

## 1. Summary of Training Completed So Far (10-Epoch Baseline)

* **Repository:** `https://github.com/RangeshPandianPT/HTIC_IITM.git`
* **Model:** D-FINE Nano (`HGNetv2-B0` backbone, 3,723,305 parameters, 7.12 GFLOPs, `num_classes: 1` for `Artery`)
* **Dataset (Strict Patient-Independent Split — 0% Patient Leakage):**
  * **Train:** 190 patients — 65,398 images (37,568 artery boxes, 27,830 background strips)
  * **Validation:** 24 patients — 9,097 images (5,650 artery boxes, 3,447 background strips)
  * **Test (Held-Out):** 24 patients — 8,090 images (3,929 artery boxes, 4,161 background strips)
* **Previous Hardware & Config:**
  * GPU: NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)
  * Config: `D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml`
  * Dataset Config: `D-FINE/configs/dataset/htic_patient_split.yml`
  * Batch Size: `4` (`total_batch_size: 4`, `num_workers: 0`), `use_amp: True`, `use_ema: True`
  * Optimizer: `AdamW` (`lr: 0.0008`, backbone `lr: 0.0004`, `weight_decay: 0.0001`)
  * Epochs Completed: `10` (`code_epoch` 0 through 9)

### Key Validation Metrics Achieved (10 Epochs)
| Metric | Best (Epoch 4) | Final (Epoch 10) |
| :--- | :---: | :---: |
| **Val mAP@50:95** | **70.97%** | 70.52% |
| **Val mAP@50** | **87.00%** | 86.97% |
| **Val mAP@75** | 81.74% | **81.90%** |
| **Val Precision** | 75.68% | 75.53% |
| **Val Recall** | **98.07%** | 97.73% |
| **Val F1-Score** | **85.43%** | 85.21% |
| **TP / FP / FN** | — | 5,522 / 1,789 / 128 |

> **Why train 25–50 epochs on a higher-GPU PC?**
> At Epoch 10, `train_loss` was still steadily decreasing (`12.35` → `9.81`), and `total_batch_size: 4` was constrained by 4 GB VRAM. Training for **25–50 epochs** with a larger batch size (16–32+) and proper Stage-2 augmentation cutoff will improve box localization (`mAP@50:95`) and reduce false positives on empty background strips (`1,789 / 3,447`).

---

## 2. Step-by-Step Setup on the New PC

### Step 1: Clone the Repository
```bash
git clone https://github.com/RangeshPandianPT/HTIC_IITM.git
cd HTIC_IITM
```

### Step 2: Transfer Git-Ignored Assets from the Old PC
Because `.gitignore` excludes large datasets and model weights from GitHub, copy these folders/files manually (via external drive, SCP, or cloud storage) into the same relative paths inside `HTIC_IITM/`:

1. **Dataset Images & Annotations (Required for both scratch & resume):**
   * `images/` (contains `train/`, `val/`, `test/` ultrasound frames)
   * `annotations/` (contains `instances_train_patient_split.json`, `instances_val_patient_split.json`, `instances_test_patient_split.json`)
   * *(Optional)* `txt_labels/` if you plan to regenerate splits.
2. **Existing 10-Epoch Checkpoints (Required only if resuming/fine-tuning):**
   * `Output/dfine_hgnetv2_n_patient_split/best_stg1.pth` (~60.8 MB)
   * `Output/dfine_hgnetv2_n_patient_split/best_stg2.pth` (~60.8 MB)
   * `Output/dfine_hgnetv2_n_patient_split/last.pth` (~60.7 MB)

### Step 3: Create Python Environment & Install Dependencies
```bash
python -m venv venv

# Windows:
venv\Scripts\activate
# Linux:
# source venv/bin/activate

# Install PyTorch with CUDA matching your new GPU (example for CUDA 12.1):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install project & D-FINE dependencies:
pip install -r requirements.txt
pip install -r D-FINE/requirements.txt
pip install -r artery-detection-ui/requirements.txt
```

### Step 4: Verify GPU, Paths, and Data Integrity
```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python tests/test_patient_split_integrity.py
```

---

## 3. Update Configs for the New PC & 25–50 Epoch Target

Before launching training on the new PC, check two YAML files:

### A. Update Dataset Paths (`D-FINE/configs/dataset/htic_patient_split.yml`)
If your project is not located at `d:/HTIC/` on the new PC, update `img_folder` and `ann_file` paths in `D-FINE/configs/dataset/htic_patient_split.yml`:
```yaml
train_dataloader:
  dataset:
    img_folder: ./images
    ann_file: ./annotations/instances_train_patient_split.json
val_dataloader:
  dataset:
    img_folder: ./images
    ann_file: ./annotations/instances_val_patient_split.json
test_dataloader:
  dataset:
    img_folder: ./images
    ann_file: ./annotations/instances_test_patient_split.json
```
*(Relative paths like `./images` work cleanly when running `python D-FINE/train.py ...` from the repo root.)*

### B. Scale Hyperparameters (`D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml`)
Recommended adjustments for a higher-VRAM GPU (12 GB–24 GB+):
* **`output_dir`**: Change `D:/HTIC/output/dfine_hgnetv2_n_patient_split` to a clean path or `./Output/dfine_hgnetv2_n_50ep`.
* **`epochs`**: Set to `25` or `50` (target range).
* **`transforms.policy.epoch` & `collate_fn.stop_epoch`**: Set to ~80–90% of total epochs so Stage 2 fine-tuning disables heavy augmentations cleanly:
  * For **25 epochs**: `epoch: 22` and `stop_epoch: 22`
  * For **50 epochs**: `epoch: 45` and `stop_epoch: 45`
* **`total_batch_size` & `num_workers`**:
  * **12–16 GB VRAM:** `total_batch_size: 16`, `num_workers: 4`
  * **24 GB+ VRAM (RTX 3090/4090/A5000):** `total_batch_size: 32` (or `64`), `num_workers: 4`–`8`
  * *(Note: On Windows, if `DataLoader` multiprocessing causes issues, keep `num_workers: 0` or `2`.)*

---

## 4. Training Commands (Continue vs. From Scratch)

Run all commands from the repository root (`HTIC_IITM/`).

### Option A: Continue / Resume from the 10-Epoch Checkpoint
Use `-r` (resume optimizer + epoch counter) with `last.pth`, **or** `-t` (fine-tune weights from Epoch 0 with a fresh scheduler) with `best_stg1.pth`:

* **Resume exact training state (`last.pth`) up to 35 or 50 epochs:**
  ```bash
  python D-FINE/train.py \
    -c D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml \
    -r Output/dfine_hgnetv2_n_patient_split/last.pth \
    --use-amp \
    -u epochs=50 train_dataloader.total_batch_size=32 val_dataloader.total_batch_size=32
  ```
* **Fine-tune from best Stage-1 weights (`best_stg1.pth`) with a fresh 25–50 epoch schedule:**
  ```bash
  python D-FINE/train.py \
    -c D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml \
    -t Output/dfine_hgnetv2_n_patient_split/best_stg1.pth \
    --use-amp \
    -u epochs=35 output_dir=Output/dfine_hgnetv2_n_finetune_35ep train_dataloader.total_batch_size=32 val_dataloader.total_batch_size=32
  ```

### Option B: Start Fresh from Scratch (25–50 Epochs)
Train from epoch 0 with a clean output directory (no `-r` or `-t`):
```bash
python D-FINE/train.py \
  -c D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml \
  --use-amp \
  -u epochs=50 output_dir=Output/dfine_hgnetv2_n_scratch_50ep train_dataloader.total_batch_size=32 val_dataloader.total_batch_size=32
```

---

## 5. Post-Training Evaluation & Streamlit UI

1. **Evaluate on Validation / Held-Out Test Set:**
   ```bash
   python D-FINE/train.py \
     -c D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml \
     -r Output/dfine_hgnetv2_n_scratch_50ep/best_stg1.pth \
     --test-only
   ```
2. **Run Inference Smoke Test & UI Test Suite:**
   ```bash
   python scripts/evaluation/smoke_test_patient_split.py
   python artery-detection-ui/test_suite.py
   ```
3. **Launch the Streamlit Studio with New Weights:**
   ```bash
   set DFINE_CHECKPOINT=Output/dfine_hgnetv2_n_scratch_50ep/best_stg1.pth
   streamlit run artery-detection-ui/app.py
   ```

---

## 6. Copy-Paste AI Coding Agent Handoff Prompt

Paste the prompt below into your AI coding assistant on the new PC so it immediately understands the project state and prepares the 25–50 epoch training run:

```text
You are working on the HTIC D-FINE Nano Ultrasound Artery Detection repository (cloned from https://github.com/RangeshPandianPT/HTIC_IITM.git).

### Project Context & Completed Baseline (10 Epochs)
- Task: Single-class bounding box detection (`num_classes: 1`, class "Artery") on B-mode / strip ultrasound images.
- Model: D-FINE Nano with HGNetv2-B0 backbone (~3.72M parameters).
- Dataset: Strictly partitioned with a patient-independent split (0% patient leakage):
  - Train: 190 patients (65,398 images) -> `annotations/instances_train_patient_split.json`
  - Val: 24 patients (9,097 images) -> `annotations/instances_val_patient_split.json`
  - Test (held out): 24 patients (8,090 images) -> `annotations/instances_test_patient_split.json`
- Previous 10-epoch training was run on a 4 GB RTX 3050 Laptop GPU (`total_batch_size: 4`, `num_workers: 0`, `lr: 0.0008`, backbone `lr: 0.0004`, `use_amp: True`, `use_ema: True`).
- 10-epoch results (`docs/reports/epoch10_completed.json`, `docs/reports/training_log_patient_split.md`):
  - Best Val mAP@50:95 = 70.97% (Epoch 4); Final Epoch 10 Val mAP@50:95 = 70.52%, Val mAP@50 = 86.97%, Val mAP@75 = 81.90%, Precision = 75.53%, Recall = 97.73%, F1 = 85.21%, train_loss = 9.8055 (still decreasing).

### Your Task on This New Higher-GPU PC
1. Inspect the GPU VRAM and CPU cores available on this machine, and verify that `images/`, `annotations/`, and (if present) `Output/dfine_hgnetv2_n_patient_split/*.pth` exist and pass `tests/test_patient_split_integrity.py`.
2. Update `D-FINE/configs/dataset/htic_patient_split.yml` and `D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml` (or create a new config variant) for this PC's paths and higher GPU:
   - Set target `epochs` between 25 and 50 (ask me or default to 50 epochs).
   - Scale `transforms.policy.epoch` and `collate_fn.stop_epoch` to `epochs - 5` (for Stage 2 fine-tuning).
   - Scale `total_batch_size` (e.g. 16, 32, or 64) and `num_workers` to match this machine's VRAM/OS.
3. Ask me whether I want to:
   - (A) Resume/fine-tune from the 10-epoch checkpoint (`-r last.pth` or `-t best_stg1.pth`), OR
   - (B) Train from scratch for 25–50 epochs.
4. Launch training using `D-FINE/train.py`, monitor progress, and after completion run `--test-only` evaluation and update `artery-detection-ui` to point to the best new checkpoint.
```
