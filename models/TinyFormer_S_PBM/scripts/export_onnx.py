"""
ONNX Export & Validation Script for TinyFormer-S-PBM
====================================================
Exports TinyFormer-S-PBM (with PostProcessor or raw logits/boxes) to ONNX,
validates ONNX Runtime outputs against PyTorch predictions, and documents
dynamic batch/spatial export and TensorRT conversion for RTX 4090.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from src.model import build_tinyformer_model


class TinyFormerExportWrapper(nn.Module):
    """Wraps TinyFormer model + PostProcessor for clean ONNX export."""

    def __init__(self, model: nn.Module, postprocessor: nn.Module):
        super().__init__()
        self.model = model
        self.postprocessor = postprocessor

    def forward(self, images: torch.Tensor, orig_target_sizes: torch.Tensor):
        outputs = self.model(images)
        return self.postprocessor(outputs, orig_target_sizes)


def export_and_validate(
    model_cfg_path: Path,
    checkpoint_path: Path,
    output_onnx: Path,
    dynamic_batch: bool = True,
    opset: int = 17,
) -> None:
    model, postprocessor, _ = build_tinyformer_model(
        model_cfg_path=model_cfg_path,
        checkpoint_path=checkpoint_path if checkpoint_path.is_file() else None,
        device="cpu",
        eval_mode=True,
    )
    wrapper = TinyFormerExportWrapper(model, postprocessor).eval()

    dummy_img = torch.randn(1, 3, 640, 640, dtype=torch.float32)
    dummy_size = torch.tensor([[640, 640]], dtype=torch.int64)

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            "images": {0: "batch_size"},
            "orig_target_sizes": {0: "batch_size"},
            "labels": {0: "batch_size"},
            "boxes": {0: "batch_size"},
            "scores": {0: "batch_size"},
        }

    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_img, dummy_size),
        str(output_onnx),
        input_names=["images", "orig_target_sizes"],
        output_names=["labels", "boxes", "scores"],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
    print(f"[OK] Exported ONNX model -> {output_onnx}")

    # Validate with ONNX Runtime against PyTorch
    import onnx
    import onnxruntime as ort

    onnx_model = onnx.load(str(output_onnx))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        pt_out = wrapper(dummy_img, dummy_size)
        pt_labels, pt_boxes, pt_scores = pt_out[0], pt_out[1], pt_out[2]

    sess = ort.InferenceSession(str(output_onnx), providers=["CPUExecutionProvider"])
    ort_labels, ort_boxes, ort_scores = sess.run(
        None,
        {"images": dummy_img.numpy(), "orig_target_sizes": dummy_size.numpy()},
    )

    max_box_diff = float(np.max(np.abs(pt_boxes.numpy() - ort_boxes)))
    max_score_diff = float(np.max(np.abs(pt_scores.numpy() - ort_scores)))
    print(f"[VALIDATION] Max Box Diff: {max_box_diff:.6f} | Max Score Diff: {max_score_diff:.6f}")

    if max_box_diff > 1e-2 or max_score_diff > 1e-2:
        raise RuntimeError("ONNX Runtime output diverged beyond tolerance from PyTorch!")
    print("[OK] ONNX Runtime validation matched PyTorch outputs.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and validate TinyFormer-S-PBM ONNX model")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PACKAGE_ROOT / "configs" / "tinyformer_s_pbm.yaml"),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PACKAGE_ROOT / "checkpoints" / "best_tinyformer_s_pbm.pth"),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PACKAGE_ROOT / "weights" / "tinyformer_s_pbm.onnx"),
    )
    parser.add_argument("--no-dynamic-batch", action="store_true", help="Fix batch_size=1 for static TensorRT export")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    export_and_validate(
        model_cfg_path=Path(args.config),
        checkpoint_path=Path(args.checkpoint),
        output_onnx=Path(args.output),
        dynamic_batch=not args.no_dynamic_batch,
        opset=args.opset,
    )


if __name__ == "__main__":
    main()
