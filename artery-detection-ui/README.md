# Artery Detection Studio: Professional Medical AI Workstation

A clinical research dashboard built with **Streamlit** and **PyTorch**, designed for real-time ultrasound arterial boundary localization, lumen morphology quantification, and PACS-ready diagnostic reporting using a custom-trained **D-FINE Nano** object detection model (HGNetv2-B0 backbone).

---

## 🌟 Key Capabilities & UI Highlights

- **Clinical Glassmorphism Design System**: Modern medical workstation theme featuring deep slate tones, polished typography (`Plus Jakarta Sans`, `JetBrains Mono`), animated live inference telemetry pulse, and interactive hover cards.
- **Trained D-FINE Nano Architecture**: Utilizes HGNetv2-B0 backbone trained on patient-split ultrasound datasets (`best_stg1.pth`, 24.7 MB).
- **Sub-Second Real-Time Inference**: Hardware-accelerated GPU execution on NVIDIA CUDA with automatic CPU fallback.
- **Multi-Style Overlay & HUD Renderer**:
  - `Clinical HUD`: Corner reticle brackets with adjustable translucent vessel lumen wash (0–40% opacity).
  - `Surgical Target`: Centroid precision crosshairs (`+`) designed for puncture and biopsy guidance.
  - `Classic Solid`: High-contrast solid stroke borders with contrast drop-shadow.
- **Multi-View Visual Inspection Workspace**:
  - **Tab 1: Visual Comparison & Overlay**: Side-by-side dual view, full focus annotated view, and raw B-mode ultrasound.
  - **Tab 2: Vessel Lumen Inspector (ROI Gallery)**: Extracts high-magnification cropped patches of each detected artery with measurements (width, height, area, aspect ratio, and morphological classification).
  - **Tab 3: Quantitative Vascular Analytics**: Interactive Plotly charts (confidence score distribution, caliper width vs. height scatter) and sortable data tables.
  - **Tab 4: Clinical Report & PACS Archival**: Printable diagnostic HTML case report preview, plus one-click exports for PNG, CSV, JSON, and HTML.
- **Interactive Patient Cohort Selector**: Instant one-click testing of curated validation patient ultrasound frames without requiring manual uploads.

---

## 📁 Project Architecture

```
d:/HTIC/artery-detection-ui/
├── app.py                  # Main Streamlit application and reactive state management
├── inference.py            # Decoupled D-FINE Nano PyTorch model loader and inference engine
├── visualization.py        # High-contrast annotation, HUD reticles, ROI crops, and export serializers
├── test_suite.py           # Comprehensive 5-part automated test suite (100% green)
├── requirements.txt        # Runtime dependencies
├── IMPLEMENTATION_PLAN.md  # Detailed architecture and verification blueprint
├── README.md               # Documentation and quickstart guide
└── .streamlit/
    └── config.toml         # Clinical UI theme settings
```

---

## 🚀 Quickstart & Launch Instructions

### 1. Environment Verification
Ensure your Python environment has PyTorch, Torchvision, and Streamlit installed:

```bash
cd d:\HTIC\artery-detection-ui
pip install -r requirements.txt
```

### 2. Launch the Streamlit Application

Run the application directly via Streamlit:

```bash
streamlit run d:\HTIC\artery-detection-ui\app.py
```

The application will open in your default browser at `http://localhost:8501`.

---

## ⚙️ Model Checkpoints & Configuration

By default, the application automatically searches for and loads:
- **Configuration**: `d:/HTIC/D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml`
- **Primary Checkpoint**: `d:/HTIC/Output/dfine_hgnetv2_n_patient_split/best_stg1.pth` (Stage 1 Best EMA Weights)
- **Fallback Checkpoint**: `d:/HTIC/Output/dfine_hgnetv2_n_patient_split/last.pth` (Final Epoch 10 Weights)

---

## 🧪 Verification & Automated Test Suite

Run the full automated test suite covering telemetry, missing weights handling, coordinate clipping, zero-detections, ROI lumen cropping, and HTML clinical report generation:

```bash
python d:\HTIC\artery-detection-ui\test_suite.py
```

---

## ⚠️ Medical Research Prototype Disclaimer

> **Research Prototype Only**  
> This application is developed strictly for research, benchmarking, and demonstration purposes. Model predictions are probabilistic and must be verified by a certified medical imaging professional or radiologist. It is not cleared for clinical diagnosis, patient triage, or direct interventional procedures.
