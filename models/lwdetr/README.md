# LW-DETR Medium — Carotid Artery Ultrasound Detection (Training & Deployment Guide)

Single-class (`artery`, class `0`) carotid artery ultrasound detector built on `LwDetrForObjectDetection` (`lwdetr_medium_60e_coco`, `27.92M` parameters, `640×640` input).

---

## 1. Verified Benchmark Results

Evaluated on the patient-independent split (238 patients / 82,585 frames, 0 patient overlap) and the separate Edge Case Data cohort (`edge_coco_id0.json`, 594 frames, 306 boxes):

| Split | Checkpoint | mAP@50:95 | mAP@50 | mAP@75 | Precision (`0.50`) | Recall (`0.50`) | F1 (`0.50`) | Mean IoU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** (9,097 imgs) | `best_lwdetr_medium.pth` | 69.94% | 87.98% | 82.19% | 80.73% | 94.23% | 86.96% | 69.18% |
| **Held-Out Test** (8,090 imgs) | `best_lwdetr_medium.pth` | 62.66% | 82.52% | 74.88% | 78.91% | 89.87% | 84.03% | 64.56% |
| **Edge Case Data** (594 imgs) | `best_lwdetr_medium.pth` | 81.82% | 91.04% | 91.04% | 70.89% | 98.69% | 82.51% | 65.85% |

**Inference Latency (RTX 4090, `batch=1`, `640×640`, `bfloat16` AMP):**
- **Mean:** `9.58 ms` | **Median (p50):** `9.54 ms` | **p95:** `9.83 ms` | **Throughput:** `104.4 FPS`

**Confidence-Threshold Operating Points (`IoU=0.50`, `Validator`):**
- **`conf = 0.45`** *(high-recall clinical safety)*: Val F1 `86.83%` (`95.56%` R) | Edge Recall **`99.67%`** (`1` FN, `80.37%` F1)
- **`conf = 0.50`** *(balanced default)*: Val F1 **`86.96%`** (`94.23%` R) | Edge Recall `98.69%` (`4` FNs, `82.29%` F1)
- **`conf = 0.65`** *(high-precision)*: Val F1 `85.44%` (`87.01%` R) | Edge F1 **`87.50%`** (`93.79%` R)

---

## 2. Environment Setup

### Verified Software Stack
- **OS:** Windows 10/11 (x64)
- **GPU:** NVIDIA RTX 4090 (CUDA `13.0`)
- **Python:** `3.14.7`
- **Core Packages:** `torch==2.14.1+cu130`, `transformers==5.25.0` (required for `LwDetrForObjectDetection`), `pillow==13.0.0`, `faster-coco-eval>=1.6.6`, `tensorboard>=2.14.0`

### Create Virtual Environment & Install Dependencies

From `HTIC_IITM-main\`:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install PyTorch with CUDA support (adjust index-url to match your CUDA driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# Install project dependencies + recent transformers for LwDetrForObjectDetection
pip install -r requirements.txt
pip install --upgrade "transformers>=5.0.0"
```

Verify CUDA and LW-DETR imports:

```powershell
.\venv\Scripts\python.exe -c "import torch, transformers; from transformers import LwDetrForObjectDetection; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"
```

> **Windows Stability Tip:** Keep `--num-workers 0` and cap CPU host threads (`OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`) to prevent Windows DataLoader worker crashes and CPU throttling.

---

## 3. Expected Directory & Dataset Layout

```text
HTIC_IITM-main/
├── images/
│   ├── train/ ...
│   ├── val/ ...
│   └── test/ ...
├── annotations/
│   ├── instances_train_patient_split.json
│   ├── instances_val_patient_split.json
│   └── instances_test_patient_split.json
├── Edge Case Data/
│   ├── images/ ...
│   └── edge_coco_id0.json          # category_id remapped 2 -> 0
└── models/lwdetr/
    ├── pretrained/lwdetr_medium_60e_coco/
    ├── output/lwdetr_medium_patient_split/
    │   ├── best_lwdetr_medium.pth  # Best EMA checkpoint
    │   ├── hf_best/                # HuggingFace-format export
    │   └── last.pth
    └── train.py
```

---

## 4. Reproducing the 30-Epoch Training

Run from `HTIC_IITM-main\`:

```powershell
$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"

.\venv\Scripts\python.exe -u models\lwdetr\train.py `
  --epochs 30 `
  --stop-aug-epoch 25 `
  --batch-size 16 `
  --val-batch-size 32 `
  --grad-accum 2 `
  --num-workers 0 `
  --img-size 640 `
  --lr 1e-4 `
  --backbone-lr 5e-5 `
  --weight-decay 1e-4 `
  --warmup-steps 500 `
  --ema-decay 0.9999 `
  --seed 42
```

### Resuming After Interruption
```powershell
.\venv\Scripts\python.exe -u models\lwdetr\train.py --epochs 30 --num-workers 0 --val-batch-size 16 --seed 42 --resume models\lwdetr\output\lwdetr_medium_patient_split\last.pth
```

### Recovering from EMA Buffer Drift (if validation mAP drops to `0.00%`)
If a resumed checkpoint exhibits an EMA BatchNorm/buffer spike, reset EMA from the live model weights with `--reset-ema`:
```powershell
.\venv\Scripts\python.exe -u models\lwdetr\train.py --epochs 30 --num-workers 0 --val-batch-size 16 --seed 42 --resume models\lwdetr\output\lwdetr_medium_patient_split\last.pth --reset-ema
```

---

## 5. Reproducing Evaluation

### Held-Out Test Split (8,090 images)
```powershell
.\venv\Scripts\python.exe -u models\lwdetr\train.py `
  --test-only --eval-split test --num-workers 0 --val-batch-size 32 `
  --resume models\lwdetr\output\lwdetr_medium_patient_split\best_lwdetr_medium.pth
```

### Edge Case Data (594 images)
Use `edge_coco_id0.json` (which maps `category_id: 2 -> 0` to match the single-class model):
```powershell
.\venv\Scripts\python.exe -u models\lwdetr\train.py `
  --test-only --eval-split val --num-workers 0 --val-batch-size 32 `
  --img-dir "Edge Case Data\images" `
  --val-ann "Edge Case Data\edge_coco_id0.json" `
  --resume models\lwdetr\output\lwdetr_medium_patient_split\best_lwdetr_medium.pth
```

---

## 6. Live Deployment Guide

For live deployment, **always replicate the exact `640×640` letterbox preprocessing and `unletterbox_boxes` coordinate unscaling** from `models\lwdetr\train.py`:

```python
import sys
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoImageProcessor, LwDetrForObjectDetection

REPO_ROOT = Path(r"C:\Users\FusionGamingMasterPC\Desktop\Model Training\HTIC_IITM-main")
sys.path.insert(0, str(REPO_ROOT / "models" / "lwdetr"))
import train as lw_train

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_dir = REPO_ROOT / "models" / "lwdetr" / "pretrained" / "lwdetr_medium_60e_coco"
ckpt_path = REPO_ROOT / "models" / "lwdetr" / "output" / "lwdetr_medium_patient_split" / "best_lwdetr_medium.pth"

processor = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
model = LwDetrForObjectDetection.from_pretrained(
    str(model_dir),
    num_labels=1,
    id2label={0: "artery"},
    label2id={"artery": 0},
    ignore_mismatched_sizes=True,
    use_kernels=False,
    local_files_only=True,
)
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["ema"]["module"])
model = model.to(device).eval()

def predict_frame(pil_img: Image.Image, conf_thresh: float = 0.45):
    orig_w, orig_h = pil_img.size
    empty_boxes = torch.zeros((0, 4), dtype=torch.float32)
    letterboxed, _, _, _ = lw_train.letterbox_resize_and_pad(pil_img.convert("RGB"), empty_boxes, target_size=640)
    inputs = processor(images=letterboxed, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(pixel_values=pixel_values)

    outputs_fp32 = type(outputs)(**{
        k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
        for k, v in outputs.items()
    })
    canvas_size = torch.tensor([[640, 640]], dtype=torch.int64, device=device)
    res = processor.post_process_object_detection(
        outputs_fp32, threshold=conf_thresh, target_sizes=canvas_size, top_k=300
    )[0]
    boxes_xyxy = lw_train.unletterbox_boxes(res["boxes"], orig_h=orig_h, orig_w=orig_w, target_size=640)
    return boxes_xyxy.cpu(), res["scores"].cpu(), res["labels"].cpu()
```

### Deployment Checklist
1. **Use EMA weights:** `ckpt["ema"]["module"]` inside `best_lwdetr_medium.pth` (or `output\lwdetr_medium_patient_split\hf_best`).
2. **Match preprocessing:** Use `640×640` letterbox padding (`letterbox_resize_and_pad`) + `unletterbox_boxes` so bounding boxes map accurately back to native ultrasound frame resolution.
3. **Select threshold:** Use `conf_thresh=0.45` to maximize artery recall (`99.67%` on Edge Case Data) or `conf_thresh=0.50` for balanced F1 (`86.96%` Val / `84.03%` Test).
4. **Live video smoothing:** Since each carotid ultrasound frame typically contains 1 target artery, apply `top_k=1` (or `2`) and temporal persistence (e.g. 2-of-3 consecutive frames) to suppress transient false positives.
