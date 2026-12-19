# D-FINE Nano: Artery Detection in Ultrasound Images

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![D-FINE Nano](https://img.shields.io/badge/Architecture-D--FINE%20Nano-teal.svg)](https://github.com/PeterL1n/D-FINE)
[![Backbone](https://img.shields.io/badge/Backbone-HGNetv2--B0-green.svg)]()
[![Validation mAP](https://img.shields.io/badge/Val%20mAP@50:95-70.52%25-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey.svg)]()

An advanced, real-time medical object-detection system engineered for precise **artery localization in B-mode and strip ultrasound images**. Powered by the state-of-the-art **D-FINE Nano** detector with a high-performance **HGNetv2-B0** backbone, trained with a rigorous **patient-independent cross-validation protocol**.

---

## 📑 Table of Contents
1. [Project Overview & Key Milestones](#-project-overview--key-milestones)
2. [End-to-End Pipeline Architecture](#-end-to-end-pipeline-architecture)
3. [Repository Structure](#-repository-structure)
4. [Prerequisites & Environment Setup](#-prerequisites--environment-setup)
5. [Dataset Preparation & Patient-Level Splitting](#-dataset-preparation--patient-level-splitting)
6. [Training Workflow](#-training-workflow)
   - [Starting Training from Scratch](#starting-training-from-scratch)
   - [Resuming from a Checkpoint](#resuming-from-a-checkpoint)
7. [Evaluation & Benchmark Metrics](#-evaluation--benchmark-metrics)
8. [Inference & Interactive Web Studio](#-inference--interactive-web-studio)
9. [Research Documentation & Reports](#-research-documentation--reports)
10. [Medical Disclaimer](#-medical-disclaimer)

---

## 🔬 Project Overview & Key Milestones

Localizing arterial structures in ultrasound imaging is challenging due to acoustic shadowing, speckle noise, and patient morphological variance. This project adapts the **D-FINE Nano** DETR-based detector to solve these challenges with real-time performance.

### 🏆 Completed Stage 1 Training Milestone (10 Epochs)
Trained on NVIDIA RTX GPU hardware using a strict **patient-independent split** (70% Train / 15% Val / 15% Test) with zero patient identity leakage:

| Milestone / Metric | Validation Score | Note |
| :--- | :--- | :--- |
| **Best Val mAP@50:95 (Epoch 4)** | **70.97%** | Peak fine-grained bounding box localization |
| **Final Val mAP@50:95 (Epoch 10)** | **70.52%** | Sustained convergence across 10 epochs |
| **Final Val mAP@50** | **86.97%** | Detection accuracy at IoU = 0.50 |
| **Final Val mAP@75** | **81.90%** | Strict clinical boundary alignment |
| **Final Val Recall** | **97.73%** | 5,522 True Positives detected (128 False Negatives) |
| **Final Val F1-Score** | **85.21%** | Harmonic mean of precision and recall |
| **Inference Latency** | **~25–40 ms** | Real-time deployable on desktop GPU |

*Note: All reported scores represent validation metrics on the patient-independent split.*

---

## 🔄 End-to-End Pipeline Architecture

```
[ Raw Ultrasound Strip Images & Labels ]
                   │
                   ▼
  1. scripts/dataset_preparation/create_patient_split.py
     └─ Strict 70/15/15 Patient ID Partitioning
                   │
                   ▼
  2. scripts/annotation_conversion/convert_yolo_to_coco.py
     └─ Generates Standardized COCO JSON Annotations
                   │
                   ▼
  3. D-FINE/train.py -c configs/model/dfine_hgnetv2_n_patient_split.yml
     └─ Stage 1 Fine-Tuning with HGNetv2-B0 & Variable Focal Loss
                   │
                   ▼
  4. scripts/evaluation/smoke_test_patient_split.py
     └─ Automated Verification & Boundary Clipping Check
                   │
                   ▼
  5. artery-detection-ui/app.py
     └─ Clinical Streamlit Studio for Real-Time Ultrasound Inspection
```

---

## 📁 Repository Structure

```
.
├── README.md                                # Root technical documentation
├── requirements.txt                         # Unified project dependencies
├── .gitignore                               # Production gitignore
├── PROJECT_DETAILED_REPORT.md               # Scientific research log
│
├── configs/                                 # Shared Dataset Configurations
│   └── dataset/
│       ├── htic_patient_split.yml           # Patient-independent COCO dataset paths
│       └── ...
│
├── scripts/                                 # Shared Data Preparation & Conversion
│   ├── dataset_preparation/                 # Preprocessing & split integrity
│   │   ├── audit_dataset.py                 # Dataset resolution & corrupted image audit
│   │   ├── create_patient_split.py          # 70/15/15 patient split generator
│   │   ├── verify_patient_split.py          # Verifies 0% patient leakage
│   │   └── visualize_annotations.py         # Ground-truth bounding box visualizer
│   └── annotation_conversion/               # Format converters
│       ├── convert_yolo_to_coco.py          # YOLO format -> COCO JSON
│       └── convert_yolo_to_coco_twoclass.py # Multi-class experimental converter
│
├── models/                                  # Model-Specific Workspaces
│   ├── dfine/                               # D-FINE Nano (HGNetv2-B0) Workspace
│   │   ├── configs/                         # Model YAML configs
│   │   ├── scripts/                         # Training, evaluation & report scripts
│   │   ├── notebooks/                       # RTX 4090 & Colab/Kaggle notebooks
│   │   ├── reports/                         # 10-epoch PDF, CSV & JSON reports
│   │   └── README.md                        # D-FINE workspace guide
│   │
│   ├── deimv2/                              # DEIMv2 (DINOv3-S) Workspace
│   │   ├── configs/                         # DEIMv2 patient-split configs
│   │   ├── scripts/                         # Setup & training launcher scripts
│   │   ├── notebooks/                       # Research notebooks
│   │   ├── outputs/                         # Checkpoints & logs (gitignored)
│   │   ├── reports/                         # Benchmark metrics & reports
│   │   └── README.md                        # DEIMv2 setup & training guide
│   │
│   ├── lwdetr/                              # LW-DETR Medium Workspace
│   │   ├── train.py                         # Training & evaluation script
│   │   ├── output/                          # Checkpoints & HF export (gitignored)
│   │   └── README.md                        # LW-DETR benchmark & deployment guide
│   │
│   └── TinyFormer_S_PBM/                    # TinyFormer-S-PBM Workspace
│       ├── configs/                         # Training & dataset YAML configs
│       ├── src/                             # Modular dataset, model, trainer, eval & inference
│       ├── scripts/                         # Train, evaluate, live video & ONNX export
│       └── README.md                        # TinyFormer-S-PBM guide
│
├── artery-detection-ui/                     # Interactive Streamlit Web App
│   ├── app.py                               # UI application
│   ├── inference.py                         # Standalone PyTorch inference engine
│   ├── visualization.py                     # High-contrast medical annotation engine
│   ├── test_suite.py                        # Automated unit tests
│   ├── requirements.txt                     # UI dependencies
│   ├── README.md                            # UI user manual
│   └── .streamlit/
│       └── config.toml                      # Clinical light theme configuration
│
├── docs/                                    # Shared Documentation & Handoff Guides
│   ├── COLAB_KAGGLE_QUICKSTART.md           # Cloud training quickstart
│   ├── NEW_PC_TRAINING_HANDOFF.md           # High-GPU 25-50 epoch & AI handoff guide
│   └── dataset_annotation_template_sample.csv # Annotation schema template
│
└── D-FINE/                                  # Core D-FINE detector submodule
    ├── train.py                             # Main training entry point
    ├── src/                                 # Model architecture source
    └── tools/                               # Inference & export utilities
```

---

## 💻 Prerequisites & Environment Setup

### 1. Hardware Requirements
* **GPU**: NVIDIA GPU with at least 8 GB VRAM (RTX 3050, 4060, 4090, or A100).
* **RAM**: 16 GB+ recommended.
* **OS**: Linux or Windows 10/11 (CUDA 11.8+ or 12.1+).

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/your-username/D-FINE-Artery-Detection.git
cd D-FINE-Artery-Detection

# Create virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 📊 Dataset Preparation & Patient-Level Splitting

Ultrasound images often share strong morphological features across identical frames of the same patient. Splitting frames randomly leads to severe data leakage. This project enforces a **patient-level split**:

```bash
# 1. Audit raw image strips and labels
python scripts/dataset_preparation/audit_dataset.py

# 2. Generate patient-independent 70/15/15 partitions
python scripts/dataset_preparation/create_patient_split.py

# 3. Convert YOLO text bounding boxes to COCO JSON
python scripts/annotation_conversion/convert_yolo_to_coco.py

# 4. Verify 0% patient ID overlap across splits
python scripts/dataset_preparation/verify_patient_split.py
```

*Note: Raw medical ultrasound images and private patient annotations are strictly excluded from git tracking via `.gitignore`.*

---

## 🚀 Training Workflow

### Starting Training from Scratch
Run the D-FINE training entry point using the patient split configuration:

```bash
python D-FINE/train.py \
  -c D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml \
  --use-amp \
  --seed 42
```

### Resuming from a Checkpoint
To resume training from an existing checkpoint (e.g. Stage 1 best weights):

```bash
python D-FINE/train.py \
  -c D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml \
  -r Output/dfine_hgnetv2_n_patient_split/best_stg1.pth \
  --use-amp
```

Checkpoints, TensorBoard summaries, and training logs are automatically written to `Output/dfine_hgnetv2_n_patient_split/`.

---

## 📈 Evaluation & Benchmark Metrics

To evaluate an existing checkpoint on the validation split:

```bash
python D-FINE/train.py \
  -c D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml \
  -r Output/dfine_hgnetv2_n_patient_split/best_stg1.pth \
  --test-only
```

Or run the automated smoke test script:
```bash
python scripts/evaluation/smoke_test_patient_split.py
```

---

## 🖥️ Inference & Interactive Web Studio

We provide **Artery Detection Studio**, a complete Streamlit web application for real-time ultrasound inspection:

```bash
streamlit run artery-detection-ui/app.py
```

### Key UI Features:
* **Real-Time Inference**: Processes B-mode ultrasound frames in under 40 ms on GPU.
* **Side-by-Side Comparison**: Synchronous raw ultrasound view alongside bounding-box overlay.
* **High-Contrast Medical Palettes**: Designed for maximum visibility on ultrasound speckle.
* **Multi-Format Export**: Download annotated PNG frames, CSV bounding-box tables, or PACS-ready JSON metadata.
* **Quick Demo Mode**: Built-in sample loader from validation split.

---

## 📄 Research Documentation & Reports

Detailed training logs and scientific reports are stored in [`docs/reports/`](docs/reports/):
* **Final Research PDF**: [`D-FINE_Epoch10_Patient_Split_Training_Report.pdf`](docs/reports/D-FINE_Epoch10_Patient_Split_Training_Report.pdf)
* **Comprehensive Metrics Log**: [`training_log_patient_split.csv`](docs/reports/training_log_patient_split.csv)
* **Epoch-by-Epoch Progress**: [`training_log_patient_split.md`](docs/reports/training_log_patient_split.md)

---

## ⚠️ Medical Disclaimer

> **Research Prototype Only**  
> Artery detections generated by this application and model are experimental computational predictions. They require expert clinical verification and are intended solely for academic research, algorithm validation, and preclinical evaluation. This software is **not certified or approved as a medical device** and is **not intended for clinical diagnosis, patient monitoring, surgical guidance, or direct medical treatment**.
