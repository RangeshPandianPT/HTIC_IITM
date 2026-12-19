"""
Image and Bounding Box Preprocessing Utilities for TinyFormer-S-PBM.
Matches TinyFormer's ImageNet normalization and 640x640 input tensor format.
"""

from typing import List, Tuple
import numpy as np
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def yolo_to_xyxy(
    xc: float,
    yc: float,
    w: float,
    h: float,
    img_w: int,
    img_h: int,
) -> List[float]:
    """Converts normalized YOLO (xc, yc, w, h) to pixel [x1, y1, x2, y2], clipped to image bounds."""
    x1 = max(0.0, min(float(img_w), (xc - w / 2.0) * img_w))
    y1 = max(0.0, min(float(img_h), (yc - h / 2.0) * img_h))
    x2 = max(0.0, min(float(img_w), (xc + w / 2.0) * img_w))
    y2 = max(0.0, min(float(img_h), (yc + h / 2.0) * img_h))
    return [x1, y1, x2, y2]


def coco_xywh_to_xyxy(bbox: List[float], img_w: int, img_h: int) -> List[float]:
    """Converts COCO [x, y, w, h] to clipped [x1, y1, x2, y2]."""
    x, y, w, h = bbox
    x1 = max(0.0, min(float(img_w), float(x)))
    y1 = max(0.0, min(float(img_h), float(y)))
    x2 = max(0.0, min(float(img_w), float(x + w)))
    y2 = max(0.0, min(float(img_h), float(y + h)))
    return [x1, y1, x2, y2]


def preprocess_pil_image(
    image: Image.Image,
    target_size: Tuple[int, int] = (640, 640),
):
    """
    Converts a PIL RGB image to a normalized PyTorch tensor (1, 3, H, W)
    and returns original (width, height) for coordinate rescaling.
    """
    import torch
    import torchvision.transforms.functional as F

    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    resized = rgb.resize((target_size[1], target_size[0]), Image.BILINEAR)
    tensor = F.to_tensor(resized)
    tensor = F.normalize(tensor, mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))
    return tensor.unsqueeze(0), (orig_w, orig_h)


def preprocess_bgr_frame(
    frame_bgr: np.ndarray,
    target_size: Tuple[int, int] = (640, 640),
):
    """
    Converts an OpenCV BGR numpy frame to a normalized PyTorch tensor (1, 3, H, W)
    and returns original (width, height).
    """
    import cv2
    import torch

    orig_h, orig_w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    return tensor, (orig_w, orig_h)
