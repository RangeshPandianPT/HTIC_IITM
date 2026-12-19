"""
Decoupled Inference Engine for TinyFormer-S-PBM
=============================================
Separated from OpenCV/UI rendering so it can be imported directly
into a PyQt desktop application or live ultrasound video pipeline.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

from .model import build_tinyformer_model
from .transforms import preprocess_bgr_frame, preprocess_pil_image


@dataclass
class ArteryPrediction:
    boxes_xyxy: List[List[float]]
    scores: List[float]
    labels: List[int]
    latency_ms: float
    image_size: Tuple[int, int]


class TemporalBoxSmoother:
    """Optional exponential moving average (EMA) smoother for live video bounding boxes."""

    def __init__(self, alpha: float = 0.6):
        self.alpha = float(alpha)
        self.prev_box: Optional[List[float]] = None

    def update(self, boxes: List[List[float]], scores: List[float]) -> Tuple[List[List[float]], List[float]]:
        if not boxes:
            self.prev_box = None
            return [], []

        best_idx = int(np.argmax(scores))
        curr = boxes[best_idx]
        if self.prev_box is None:
            self.prev_box = curr
        else:
            self.prev_box = [
                self.alpha * c + (1.0 - self.alpha) * p
                for c, p in zip(curr, self.prev_box)
            ]
        return [self.prev_box], [scores[best_idx]]


class TinyFormerDetector:
    """Production PyTorch inference wrapper for TinyFormer-S-PBM."""

    def __init__(
        self,
        model_cfg_path: Path,
        checkpoint_path: Optional[Path] = None,
        device: str = "cuda",
        input_size: Tuple[int, int] = (640, 640),
    ):
        self.model_cfg_path = Path(model_cfg_path)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.input_size = input_size
        self.model = None
        self.postprocessor = None

    def load(self) -> None:
        self.model, self.postprocessor, _ = build_tinyformer_model(
            model_cfg_path=self.model_cfg_path,
            checkpoint_path=self.checkpoint_path,
            device=str(self.device),
            eval_mode=True,
        )

    @torch.inference_mode()
    def _run_tensor(self, tensor: torch.Tensor, orig_size: Tuple[int, int], conf_threshold: float) -> ArteryPrediction:
        if self.model is None or self.postprocessor is None:
            raise RuntimeError("TinyFormerDetector.load() must be called before inference.")

        t0 = time.perf_counter()
        tensor = tensor.to(self.device)
        orig_target_sizes = torch.tensor([[orig_size[0], orig_size[1]]], device=self.device)
        outputs = self.model(tensor)
        results = self.postprocessor(outputs, orig_target_sizes)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        res0 = results[0]
        scores = res0["scores"].detach().cpu().numpy()
        boxes = res0["boxes"].detach().cpu().numpy()
        labels = res0["labels"].detach().cpu().numpy()

        keep = scores >= conf_threshold
        kept_boxes = boxes[keep].tolist()
        kept_scores = [float(s) for s in scores[keep]]
        kept_labels = [int(l) for l in labels[keep]]

        return ArteryPrediction(
            boxes_xyxy=kept_boxes,
            scores=kept_scores,
            labels=kept_labels,
            latency_ms=round(latency_ms, 2),
            image_size=orig_size,
        )

    def predict_pil(self, image: Image.Image, conf_threshold: float = 0.25) -> ArteryPrediction:
        tensor, orig_size = preprocess_pil_image(image, target_size=self.input_size)
        return self._run_tensor(tensor, orig_size, conf_threshold)

    def predict_bgr(self, frame_bgr: np.ndarray, conf_threshold: float = 0.25) -> ArteryPrediction:
        tensor, orig_size = preprocess_bgr_frame(frame_bgr, target_size=self.input_size)
        return self._run_tensor(tensor, orig_size, conf_threshold)
