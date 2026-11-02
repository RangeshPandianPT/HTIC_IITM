# Implementation Plan: D-FINE Nano–Based Artery Detection Studio

## 1. Executive Summary & Workspace Architecture Analysis

### 1.1 Model & Training Configuration
- **Model Architecture**: D-FINE Nano (`dfine_hgnetv2_n`)
- **Backbone**: High-Performance GPU Network v2 (HGNetv2-B0)
- **Primary Task**: Object Detection on Ultrasound B-mode / Strip images
- **Target Class**: Single Class (`Artery`, Class ID: `0`)
- **Input Resolution**: 640x640x3 RGB normalized tensor
- **Training Config File**: `d:/HTIC/D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml`
- **Dataset Specification**: `d:/HTIC/D-FINE/configs/dataset/htic_patient_split.yml`
  - Patient split training with COCO format annotations (`instances_train_patient_split.json`, `instances_val_patient_split.json`)
- **Available Checkpoints**:
  - Best Checkpoint: `d:/HTIC/Output/dfine_hgnetv2_n_patient_split/best_stg1.pth` (60.78 MB, valid state dict containing EMA weights)
  - Final Checkpoint: `d:/HTIC/Output/dfine_hgnetv2_n_patient_split/last.pth` (60.69 MB)

### 1.2 Inference Mechanics & Postprocessing
- Model deployment converts both the core detection backbone/encoder-decoder and the postprocessor into deploy mode (`cfg.model.deploy()`, `cfg.postprocessor.deploy()`).
- The postprocessor transforms raw logits and normalized bounding boxes (`cxcywh`) into pixel coordinates (`xyxy`) scaled directly to `orig_target_sizes` ([W, H]).
- Output format:
  - `labels`: Tensor of shape `[1, 300]` containing integer class IDs
  - `boxes`: Tensor of shape `[1, 300, 4]` with coordinates `[x1, y1, x2, y2]` in original image pixel space
  - `scores`: Tensor of shape `[1, 300]` with sigmoid confidence probabilities in `[0.0, 1.0]`
- Coordinates must be clipped to `[0, W]` and `[0, H]` to avoid subpixel or negative margin artifacts.

---

## 2. Component Design & Project Architecture

```
d:/HTIC/artery-detection-ui/
├── app.py                  # Streamlit application UI, state management & reactive workflow
├── inference.py            # D-FINE Nano model loader, torch inference & postprocessing pipeline
├── visualization.py        # High-contrast medical annotation, bounding box drawing, coordinate clipping & metrics
├── requirements.txt        # Minimal runtime dependencies
├── README.md               # Quickstart, configuration instructions & API reference
├── IMPLEMENTATION_PLAN.md  # Detailed system architecture and verification plan
└── .streamlit/
    └── config.toml         # Theme configuration (navy, soft teal, light gray clinical theme)
```

---

## 3. Detailed Specification by Module

### 3.1 `inference.py` (Model Engine)
- **Encapsulated Class**: `ArteryDetector`
- **Core Functions**:
  - `detect_device()`: Returns `cuda` if available, otherwise `cpu`.
  - `load_model(config_path, checkpoint_path, device)`:
    - Imports `YAMLConfig` from `d:/HTIC/D-FINE`.
    - Disables pretrained backbone downloads (`HGNetv2.pretrained = False`).
    - Loads checkpoint dictionary, preferentially extracting `checkpoint['ema']['module']` or falling back to `checkpoint['model']`.
    - Compiles lightweight deployment wrapper `ModelWrapper(nn.Module)`.
    - Sets model to `.eval()`.
  - `predict(image_pil, conf_threshold)`:
    - Records inference latency with millisecond precision (`torch.cuda.Event` or `time.perf_counter`).
    - Applies `T.Resize((640, 640))` and `T.ToTensor()`.
    - Passes original dimensions `[W, H]` into `orig_target_sizes`.
    - Executes under `@torch.inference_mode()`.
    - Filters outputs by `conf_threshold`.
    - Returns structured dictionary:
      ```python
      {
          "boxes": List[[x1, y1, x2, y2]],
          "scores": List[float],
          "labels": List[int],
          "class_names": List[str],
          "latency_ms": float,
          "device": str,
          "orig_size": (w, h)
      }
      ```
- **Error Handling**: Custom exceptions (`ModelNotFoundError`, `CorruptCheckpointError`, `InferenceRuntimeError`) with human-actionable guidance.

### 3.2 `visualization.py` (Medical Imaging Visualizer)
- **High-contrast Medical Palette**:
  - Primary Bounding Box: Medical Cyan / Electric Teal (`#00E5FF` or `#00838F`) with dark outline drop-shadow for visibility on both hyperechoic (bright) and hypoechoic (dark) ultrasound tissue.
  - Label Tag: Rounded badge with contrasting font displaying `Artery: {conf:.2f}`.
- **Coordinate Integrity**:
  - Bounding boxes are strictly clipped:
    `x1 = max(0, min(W, x1))`, `y1 = max(0, min(H, y1))`
    `x2 = max(0, min(W, x2))`, `y2 = max(0, min(H, y2))`
- **Overlay Rendering**: Uses PIL `ImageDraw` on a copy of the original resolution image (no compression or distortion).
- **Export Utilities**:
  - `to_png_bytes(image)`: In-memory PNG buffer for direct download.
  - `to_csv_dataframe(detections)`: Pandas DataFrame formatted with columns `[Index, Class, Confidence, x_min, y_min, x_max, y_max]`.
  - `to_json_bytes(detections)`: JSON export for integration into PACS/DICOM research pipelines.

### 3.3 `app.py` (Streamlit Dashboard & UI/UX)
- **Aesthetic Principles**:
  - Clinical AI research light theme: Soft off-white canvas (`#F8F9FA`), slate gray cards (`#FFFFFF`, border `#E2E8F0`), deep navy typography (`#0F172A`), restrained medical teal accents (`#0EA5E9`, `#0284C7`).
- **Sidebar Elements**:
  - System Telemetry & Model Status card:
    - Model: **D-FINE Nano**
    - Backbone: **HGNetv2-B0**
    - Target: **Artery**
    - Checkpoint status (badge showing existence & file size)
    - Device indicator (`CUDA (NVIDIA GPU)` vs `CPU`)
  - Configurable Checkpoint & Config path selector (with default fallback to `best_stg1.pth`).
  - Preloaded sample ultrasound selector for quick demonstration without requiring manual upload.
- **Header**:
  - Title: **Artery Detection Studio**
  - Subtitle: *AI-assisted ultrasound artery localization using D-FINE Nano*
- **Main Workflow**:
  1. **Upload Section**: Clean drag-and-drop file uploader accepting PNG, JPG, JPEG with metadata display (resolution, file size, format).
  2. **Control Panel**:
     - Confidence threshold slider (0.05 - 1.00, default 0.35).
     - Bounding box line thickness slider (1 - 6 px, default 2 px).
     - "Run Artery Detection" primary action button.
  3. **Visual Comparison Grid**:
     - Side-by-side columns: **Original Ultrasound Image** vs **Annotated Artery Detection**.
     - Metric badges: Detections Count, Max Confidence, Mean Confidence, Inference Latency (ms), Image Dimensions.
  4. **Results Table & Download Center**:
     - Interactive DataFrame with detection coordinates.
     - One-click download buttons for Annotated PNG and CSV/JSON metadata.
  5. **Medical Research Disclaimer**:
     - Prominent callout footer: *"Research prototype only. Artery detections are model predictions and require expert verification. This application is not intended for clinical diagnosis."*

---

## 4. Verification & Testing Protocol

1. **Static Analysis & Syntax Check**: `python -m py_compile` across all created files.
2. **Model Import & Inference Smoke Test**: Standalone execution of `inference.py` on GPU and CPU with real validation ultrasound images.
3. **Visualization & Boundary Test**: Verification of bounding box clipping and annotation quality on diverse image aspect ratios.
4. **Graceful Failure Validation**: Testing app behavior when checkpoint is intentionally unlinked or image file is corrupt.
5. **Streamlit Dry-Run**: Launch validation with headless check.

---

## 5. Phase 2: Professional Medical UI/UX Workstation Enhancement

1. **Medical Glassmorphism Design System**: Modern dark slate gradient hero banner, pulsing live inference telemetry badge (`● LIVE INFERENCE ENGINE`), and responsive typography with Google Fonts (*Plus Jakarta Sans* & *JetBrains Mono*).
2. **Multi-Style HUD Overlays**: `Clinical HUD` (corner brackets + translucent lumen wash), `Surgical Target` (crosshair centroid), and `Classic Solid` with real-time caliper measurements ($W \times H\text{ px}$).
3. **Multi-View Analysis Workspace**:
   - Tab 1: Visual Comparison & Overlay (Side-by-side, Full focus, Raw).
   - Tab 2: Vessel Lumen Inspector (ROI Gallery with high-magnification cropped vessel patches).
   - Tab 3: Quantitative Vascular Analytics (interactive Plotly charts and structured caliper metrics).
   - Tab 4: PACS Interoperability & Clinical Report (Printable diagnostic HTML summary + PNG/CSV/JSON exports).
4. **Automated Test Suite Expansion**: Comprehensive 5-part verification suite covering telemetry, missing checkpoints, boundary clipping, zero detections, and ROI lumen patch extraction.
