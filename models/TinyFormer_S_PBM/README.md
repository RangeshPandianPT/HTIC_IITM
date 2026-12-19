# TinyFormer-S-PBM — Ultrasound Carotid Artery Detection

Production-ready training, evaluation, live video inference, and ONNX export pipeline for **TinyFormer-S-PBM** integrated into the HTIC ultrasound artery detection benchmark.

- **Official Repository:** [mmpmmpmmpjosh/TinyFormer](https://github.com/mmpmmpmmpjosh/TinyFormer) (pinned revision: `9075d9f`)
- **Research Paper:** [*TinyFormer: Preserving Tiny Objects in YOLO-DETR Hybrid Real-time Detectors*](https://arxiv.org/abs/2605.25046) (`arXiv:2605.25046`)
- **Target Workstation:** NVIDIA RTX 4090 (24 GB VRAM)

---

## 1. Model Overview

**TinyFormer-S-PBM** is a unified YOLO–DETR hybrid real-time object detector (~10.8M parameters, 32.6 GFLOPs, 2.36 ms TensorRT FP16 latency on RTX 3090, 51.5 AP on COCO val2017). It preserves the official architecture without simplified substitutes.

## 2. Architecture Explanation

- **Spatial Semantic Adapter (`DINOv3SSAs_4Scale` / `vit_tiny`):** Injects high-resolution spatial edge and texture cues from early stages into DINOv3 transformer tokens (`embed_dim=192`, `interaction_indexes=[3, 7, 11]`) to prevent small-object loss during coarse tokenization.
- **Parallel Bi-fusion Module (`HybridEncoder_4Scale` with PBM):** Builds high-resolution shortcuts across 4 feature strides (`[4, 8, 16, 32]`) to preserve fine-grained arterial wall boundaries.
- **NMS-Free Decoder (`DEIMTransformer`):** 4-layer DETR set-prediction decoder trained with `DEIMCriterion` (`loss_mal`, `loss_boxes`, `loss_local`) and `HungarianMatcher`.

## 3. Why TinyFormer Is Evaluated for Artery Detection

In B-mode and strip ultrasound frames, carotid and peripheral arteries can occupy small spatial footprints surrounded by acoustic speckle and shadowing. TinyFormer's **SSA** + **PBM** modules directly target fine-grained boundary preservation while keeping real-time latency for live sonography.

## 4. Installation Instructions (RTX 4090 Workstation)

Run from the **project root** (`HTIC_IITM/`):

```bash
# 1. Create and activate Python 3.11 environment
python -m venv venv_tinyformer
# Windows:
venv_tinyformer\Scripts\activate
# Linux:
# source venv_tinyformer/bin/activate

# 2. Install PyTorch with CUDA support matching your RTX 4090 driver (e.g. CUDA 12.1 or 12.4)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Install TinyFormer-S-PBM requirements
pip install -r models/TinyFormer_S_PBM/requirements.txt

# 4. Clone official TinyFormer repo (if not already present)
git clone https://github.com/mmpmmpmmpjosh/TinyFormer.git models/TinyFormer_S_PBM/TinyFormer
git -C models/TinyFormer_S_PBM/TinyFormer checkout 9075d9f

# 5. Verify GPU, CUDA, dependencies, and TinyFormer imports
python models/TinyFormer_S_PBM/scripts/check_environment.py
```

## 5. Dataset Preparation

All paths are configurable in `models/TinyFormer_S_PBM/configs/dataset_config.yaml` without editing Python code. Validate the existing patient-independent split (0% subject leakage):

```bash
python models/TinyFormer_S_PBM/scripts/prepare_dataset.py
```

Validation reports are saved to `models/TinyFormer_S_PBM/datasets/dataset_validation_report.{json,md}`.

## 6. Annotation Format

- **Raw Labels:** Normalized YOLO `.txt` (`class_id xc yc w h`) in `txt_labels/{train,val,test}/`
- **Patient-Independent COCO JSONs:** `annotations/instances_{train,val,test}_patient_split.json`
  - Category: `[{'id': 0, 'name': 'artery', 'supercategory': 'vessel'}]`
  - BBox format: `[x_min, y_min, width, height]` in pixels
  - Strict split: 190 Train / 24 Val / 24 Test unique subjects (zero subject overlap).

## 7. Pretrained Weight Setup

Check or download official weights into `models/TinyFormer_S_PBM/weights/`:

```bash
python models/TinyFormer_S_PBM/scripts/download_weights.py
```

- `vitt_distill.pt` (DINOv3 ViT-Tiny distilled backbone for training from scratch) and `tinyformer_dinov3_s_coco_pbm.pth` (COCO pretrained checkpoint for `-t` fine-tuning) are available from the [official Google Drive folder](https://drive.google.com/drive/folders/1yIsUO14g5EyTFRbDeISoNJSDqNeSgT5o).

## 8. Training Commands

Run from the **project root**:

```bash
# Dry-run config validation (does not start training)
python models/TinyFormer_S_PBM/scripts/train.py --dry-run

# Train from scratch (using vitt_distill.pt backbone weights if placed in weights/)
python models/TinyFormer_S_PBM/scripts/train.py

# Fine-tune from official COCO pretrained checkpoint
python models/TinyFormer_S_PBM/scripts/train.py -t models/TinyFormer_S_PBM/weights/tinyformer_dinov3_s_coco_pbm.pth
```

## 9. Resume Training Commands

```bash
python models/TinyFormer_S_PBM/scripts/train.py -r models/TinyFormer_S_PBM/checkpoints/last_tinyformer_s_pbm.pth
```

## 10. Evaluation Commands

```bash
python models/TinyFormer_S_PBM/scripts/evaluate.py --split test --checkpoint models/TinyFormer_S_PBM/checkpoints/best_tinyformer_s_pbm.pth
```

Outputs `evaluation_summary.{csv,json}`, `confusion_matrix.png`, `pr_curve.png`, `loss_curves.png`, and `visualizations/` under `models/TinyFormer_S_PBM/outputs/eval_test/`.

## 11. Live Video Inference Commands

```bash
# Single image
python models/TinyFormer_S_PBM/scripts/predict_image.py --image path/to/ultrasound.jpeg

# Video file with temporal EMA smoothing
python models/TinyFormer_S_PBM/scripts/predict_video.py --source path/to/cine_loop.mp4 --smooth --conf 0.25

# Live webcam (device 0)
python models/TinyFormer_S_PBM/scripts/predict_video.py --source 0 --smooth
```

*(Note: Detection outputs are research predictions and do not establish clinical suitability without expert verification.)*

## 12. ONNX Export & TensorRT Instructions

```bash
python models/TinyFormer_S_PBM/scripts/export_onnx.py --checkpoint models/TinyFormer_S_PBM/checkpoints/best_tinyformer_s_pbm.pth
```

- Supports dynamic `batch_size` by default (pass `--no-dynamic-batch` for fixed `batch_size=1`).
- Input tensor: `images` (`float32`, `[B, 3, 640, 640]`) and `orig_target_sizes` (`int64`, `[B, 2]`).
- **TensorRT Conversion on RTX 4090:**
  ```bash
  trtexec --onnx=models/TinyFormer_S_PBM/weights/tinyformer_s_pbm.onnx --saveEngine=models/TinyFormer_S_PBM/weights/tinyformer_s_pbm_fp16.engine --fp16
  ```

## 13. Troubleshooting

- **Windows `DataLoader` multiprocessing error:** Set `training.workers: 0` (or `2`) in `configs/tinyformer_s_pbm.yaml`.
- **`vitt_distill.pt` missing:** Download from the official Google Drive link above into `models/TinyFormer_S_PBM/weights/vitt_distill.pt`, or pass `-t models/TinyFormer_S_PBM/weights/tinyformer_dinov3_s_coco_pbm.pth`.
- **CUDA Out of Memory:** Reduce `training.batch_size` from `16` to `8` in `configs/tinyformer_s_pbm.yaml`.

## 14. Expected Output Folder Structure

```text
models/TinyFormer_S_PBM/
├── checkpoints/
│   ├── best_tinyformer_s_pbm.pth
│   └── last_tinyformer_s_pbm.pth
├── datasets/
│   ├── dataset_validation_report.json
│   └── dataset_validation_report.md
├── logs/
│   └── train_launcher.log
└── outputs/
    ├── compiled_tinyformer_s_pbm.yml
    ├── log.txt
    └── eval_test/
        ├── evaluation_summary.csv
        ├── evaluation_summary.json
        ├── confusion_matrix.png
        ├── pr_curve.png
        ├── loss_curves.png
        └── visualizations/
```
