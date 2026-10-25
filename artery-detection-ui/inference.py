"""
D-FINE Nano Inference Engine for Artery Detection in Ultrasound Images
======================================================================
Provides a robust, decoupled PyTorch inference pipeline utilizing the
trained D-FINE Nano architecture with HGNetv2-B0 backbone.
"""

from dataclasses import dataclass
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as T

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ArteryDetector")

# Default paths relative to workspace root (d:/HTIC)
WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_DFINE_DIR = os.getenv("DFINE_DIR", os.path.join(WORKSPACE_ROOT, "D-FINE"))
DEFAULT_CONFIG_PATH = os.getenv(
    "DFINE_CONFIG",
    os.path.join(DEFAULT_DFINE_DIR, "configs", "dfine", "custom", "dfine_hgnetv2_n_patient_split.yml")
)
DEFAULT_CHECKPOINT_PATH = os.getenv(
    "DFINE_CHECKPOINT",
    os.path.join(WORKSPACE_ROOT, "Output", "dfine_hgnetv2_n_patient_split", "best_stg1.pth")
)
FALLBACK_CHECKPOINT_PATH = os.path.join(WORKSPACE_ROOT, "Output", "dfine_hgnetv2_n_patient_split", "last.pth")

CLASS_NAMES = ["Artery"]


class ArteryDetectionException(Exception):
    """Base exception for artery detection inference errors."""
    pass


class CheckpointNotFoundError(ArteryDetectionException):
    """Raised when the specified checkpoint file does not exist."""
    pass


class ModelConfigError(ArteryDetectionException):
    """Raised when the YAML configuration fails to load or is invalid."""
    pass


class InferenceError(ArteryDetectionException):
    """Raised when an error occurs during model evaluation or tensor processing."""
    pass


@dataclass
class DetectionResult:
    """Encapsulates structured artery detection outputs."""
    boxes: List[List[float]]       # [[x1, y1, x2, y2], ...] in original image coordinates
    scores: List[float]            # [score, ...]
    labels: List[int]              # [class_id, ...]
    class_names: List[str]         # ["Artery", ...]
    latency_ms: float              # Inference latency in milliseconds
    device_used: str               # "cuda" or "cpu"
    image_size: Tuple[int, int]    # (width, height) in pixels
    threshold_applied: float       # Confidence threshold used for filtering

    @property
    def count(self) -> int:
        return len(self.scores)

    @property
    def max_confidence(self) -> float:
        return max(self.scores) if self.scores else 0.0

    @property
    def mean_confidence(self) -> float:
        return float(np.mean(self.scores)) if self.scores else 0.0


def ensure_dfine_imported(dfine_dir: str = DEFAULT_DFINE_DIR):
    """Ensures D-FINE repository is in Python sys.path and src module is imported."""
    if not os.path.exists(dfine_dir):
        raise ModelConfigError(f"D-FINE repository directory not found at: {dfine_dir}")
    
    if dfine_dir not in sys.path:
        sys.path.insert(0, dfine_dir)
    
    try:
        import src  # noqa: F401 - triggers register decorators
        from src.core import YAMLConfig  # noqa: F401
    except Exception as e:
        raise ModelConfigError(
            f"Failed to import D-FINE core module from {dfine_dir}: {str(e)}\n"
            f"Ensure all required dependencies in D-FINE/requirements.txt are installed."
        )


def get_system_telemetry() -> Dict[str, Any]:
    """Retrieves runtime hardware information and default checkpoint status."""
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "N/A"
    
    best_exists = os.path.isfile(DEFAULT_CHECKPOINT_PATH)
    last_exists = os.path.isfile(FALLBACK_CHECKPOINT_PATH)
    
    active_chk = None
    if best_exists:
        active_chk = DEFAULT_CHECKPOINT_PATH
    elif last_exists:
        active_chk = FALLBACK_CHECKPOINT_PATH

    chk_size_mb = 0.0
    if active_chk and os.path.exists(active_chk):
        chk_size_mb = os.path.getsize(active_chk) / (1024 * 1024)

    return {
        "cuda_available": cuda_available,
        "default_device": "cuda" if cuda_available else "cpu",
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "config_exists": os.path.isfile(DEFAULT_CONFIG_PATH),
        "config_path": DEFAULT_CONFIG_PATH,
        "checkpoint_exists": active_chk is not None,
        "active_checkpoint": active_chk,
        "checkpoint_size_mb": chk_size_mb,
        "best_checkpoint_exists": best_exists,
        "last_checkpoint_exists": last_exists,
    }


class ArteryDetector:
    """
    Production-grade inference interface for D-FINE Nano Artery Detector.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        dfine_dir: Optional[str] = None,
    ):
        self.dfine_dir = dfine_dir or DEFAULT_DFINE_DIR
        self.config_path = config_path or DEFAULT_CONFIG_PATH
        
        # Resolve checkpoint path
        if checkpoint_path:
            self.checkpoint_path = checkpoint_path
        elif os.path.isfile(DEFAULT_CHECKPOINT_PATH):
            self.checkpoint_path = DEFAULT_CHECKPOINT_PATH
        elif os.path.isfile(FALLBACK_CHECKPOINT_PATH):
            self.checkpoint_path = FALLBACK_CHECKPOINT_PATH
        else:
            self.checkpoint_path = DEFAULT_CHECKPOINT_PATH

        # Resolve device
        if device is not None:
            self.device_str = device
        else:
            self.device_str = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.device = torch.device(self.device_str)
        self.model: Optional[nn.Module] = None
        self.cfg = None
        self._is_loaded = False

        # Input preprocessing pipeline
        self.transform = T.Compose([
            T.Resize((640, 640)),
            T.ToTensor(),
        ])

    def load(self):
        """Loads and deploys the D-FINE Nano model onto the target device."""
        if not os.path.isfile(self.checkpoint_path):
            raise CheckpointNotFoundError(
                f"Checkpoint file not found: {self.checkpoint_path}\n"
                f"Please verify that training finished or specify an existing .pth checkpoint."
            )

        if not os.path.isfile(self.config_path):
            raise ModelConfigError(
                f"Configuration YAML file not found: {self.config_path}\n"
                f"Please verify the D-FINE configuration file path."
            )

        logger.info(f"Loading D-FINE environment from: {self.dfine_dir}")
        ensure_dfine_imported(self.dfine_dir)
        from src.core import YAMLConfig

        logger.info(f"Loading configuration: {self.config_path}")
        try:
            self.cfg = YAMLConfig(self.config_path, resume=self.checkpoint_path)
        except Exception as e:
            raise ModelConfigError(f"Failed to parse YAMLConfig from {self.config_path}: {str(e)}")

        # Disable downloading pretrained backbone weights
        if "HGNetv2" in self.cfg.yaml_cfg:
            self.cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

        logger.info(f"Loading weights from: {self.checkpoint_path}")
        try:
            checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        except Exception as e:
            raise ArteryDetectionException(f"Failed to read checkpoint weights from {self.checkpoint_path}: {str(e)}")

        # Extract weights (support EMA module or raw model dict)
        if "ema" in checkpoint and "module" in checkpoint["ema"]:
            state_dict = checkpoint["ema"]["module"]
            logger.info("Using EMA model weights from checkpoint.")
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
            logger.info("Using standard model weights from checkpoint.")
        else:
            state_dict = checkpoint
            logger.info("Using root state dictionary from checkpoint.")

        try:
            self.cfg.model.load_state_dict(state_dict)
        except Exception as e:
            raise ArteryDetectionException(f"State dict mismatch when loading into D-FINE model: {str(e)}")

        # Wrap into deploy mode container
        cfg_ref = self.cfg

        class DeployWrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = cfg_ref.model.deploy()
                self.postprocessor = cfg_ref.postprocessor.deploy()

            def forward(self, images: torch.Tensor, orig_target_sizes: torch.Tensor):
                outputs = self.model(images)
                return self.postprocessor(outputs, orig_target_sizes)

        logger.info(f"Moving deployed model to device: {self.device_str}")
        self.model = DeployWrapper().to(self.device)
        self.model.eval()
        self._is_loaded = True
        logger.info("D-FINE Nano artery detector successfully loaded and ready for inference.")

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded and self.model is not None

    def predict(
        self,
        image_input: Union[Image.Image, np.ndarray, str],
        conf_threshold: float = 0.35,
    ) -> DetectionResult:
        """
        Runs artery detection inference on an ultrasound image.

        Args:
            image_input: PIL Image, numpy array (RGB), or file path.
            conf_threshold: Confidence filtering threshold (0.0 - 1.0).

        Returns:
            DetectionResult containing predicted boxes, scores, and telemetry.
        """
        if not self.is_loaded:
            raise InferenceError("Model is not loaded. Call detector.load() before predict().")

        # Normalize input to RGB PIL Image
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image file does not exist: {image_input}")
            try:
                pil_img = Image.open(image_input).convert("RGB")
            except Exception as e:
                raise ValueError(f"Failed to open image file: {str(e)}")
        elif isinstance(image_input, np.ndarray):
            pil_img = Image.fromarray(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            pil_img = image_input.convert("RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(image_input)}")

        orig_w, orig_h = pil_img.size
        orig_size_tensor = torch.tensor([[orig_w, orig_h]], dtype=torch.float32, device=self.device)

        # Preprocess input tensor
        im_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        # Execute inference
        if self.device_str == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.inference_mode():
            labels_tensor, boxes_tensor, scores_tensor = self.model(im_tensor, orig_size_tensor)

        if self.device_str == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Post-filter and clip coordinates
        raw_scores = scores_tensor[0].cpu().numpy()
        raw_boxes = boxes_tensor[0].cpu().numpy()
        raw_labels = labels_tensor[0].cpu().numpy()

        filtered_boxes: List[List[float]] = []
        filtered_scores: List[float] = []
        filtered_labels: List[int] = []
        filtered_class_names: List[str] = []

        for box, score, label in zip(raw_boxes, raw_scores, raw_labels):
            score_float = float(score)
            if score_float >= conf_threshold:
                # Clip coordinates strictly within original image bounds
                x1 = float(np.clip(box[0], 0.0, float(orig_w)))
                y1 = float(np.clip(box[1], 0.0, float(orig_h)))
                x2 = float(np.clip(box[2], 0.0, float(orig_w)))
                y2 = float(np.clip(box[3], 0.0, float(orig_h)))

                # Ensure valid box geometry
                if x2 > x1 and y2 > y1:
                    filtered_boxes.append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)])
                    filtered_scores.append(round(score_float, 4))
                    lbl_int = int(label)
                    filtered_labels.append(lbl_int)
                    class_name = CLASS_NAMES[lbl_int] if lbl_int < len(CLASS_NAMES) else f"Class_{lbl_int}"
                    filtered_class_names.append(class_name)

        return DetectionResult(
            boxes=filtered_boxes,
            scores=filtered_scores,
            labels=filtered_labels,
            class_names=filtered_class_names,
            latency_ms=round(latency_ms, 2),
            device_used=self.device_str,
            image_size=(orig_w, orig_h),
            threshold_applied=conf_threshold,
        )
