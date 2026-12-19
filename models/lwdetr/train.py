"""Train and evaluate LW-DETR Medium (ViT-Small + C2f + 3-layer Decoder) on HTIC patient-split ultrasound dataset."""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import importlib.util
import io
import json
import math
import os
import random
import re
import sys
import time
import typing
from pathlib import Path
from typing import Any

import faster_coco_eval
import numpy as np
import torch
import torch.nn as nn
from faster_coco_eval.core.coco import COCO
from faster_coco_eval.utils.pytorch import FasterCocoEvaluator
from PIL import Image, ImageDraw, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import tv_tensors
from torchvision.transforms import v2
from transformers import AutoImageProcessor, LwDetrForObjectDetection
from transformers.models.lw_detr.modeling_lw_detr import refine_bboxes

if typing.TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

faster_coco_eval.init_as_pycocotools()

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
WEIGHT_LOSS_KEYS = ("loss_ce", "loss_bbox", "loss_giou")


def load_dfine_validator(repo_root: Path):
    """Load D-FINE's Validator class without triggering D-FINE package registries."""
    for candidate in (
        repo_root / "D-FINE" / "src" / "solver" / "validator.py",
        repo_root / "models" / "dfine" / "src" / "solver" / "validator.py",
    ):
        if candidate.exists():
            validator_path = candidate
            break
    else:
        return None
    spec = importlib.util.spec_from_file_location("htic_dfine_validator", validator_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Validator


def worker_init_fn(_worker_id: int) -> None:
    """Keep intra-op thread count low inside Windows DataLoader workers to avoid memory/thread bloat."""
    torch.set_num_threads(1)


def set_seed(seed: int) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_json_serializable(obj: Any) -> Any:
    """Convert tensors and NumPy scalars cleanly for JSON logging."""
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_serializable(v) for v in obj]
    return obj


class ModelEMA:
    """Exponential moving average with step warmup matching D-FINE / LW-DETR."""

    def __init__(self, model: nn.Module, decay: float = 0.9999, warmups: int = 2000) -> None:
        self.module = copy.deepcopy(model).eval()
        for param in self.module.parameters():
            param.requires_grad_(False)
        self.decay = decay
        self.warmups = warmups
        self.updates = 0

    def _current_decay(self) -> float:
        return self.decay * (1.0 - math.exp(-(self.updates + 1) / max(1, self.warmups)))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self._current_decay()
        msd = model.state_dict()
        for k, ema_v in self.module.state_dict().items():
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(d).add_(model_v, alpha=1.0 - d)
            else:
                ema_v.copy_(model_v)

    def state_dict(self) -> dict[str, Any]:
        return {
            "module": self.module.state_dict(),
            "updates": self.updates,
            "decay": self.decay,
            "warmups": self.warmups,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.module.load_state_dict(state["module"])
        self.updates = int(state.get("updates", 0))


def compute_letterbox_params(orig_w: int, orig_h: int, target_size: int) -> tuple[int, int, int, int, float, float]:
    """Compute aspect-ratio-preserving resize dimensions and centered padding offsets."""
    scale = min(float(target_size) / float(orig_w), float(target_size) / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    pad_left = (target_size - new_w) // 2
    pad_top = (target_size - new_h) // 2
    scale_x = float(new_w) / float(orig_w)
    scale_y = float(new_h) / float(orig_h)
    return new_w, new_h, pad_left, pad_top, scale_x, scale_y


def letterbox_resize_and_pad(
    pil_img: Image.Image,
    boxes_xyxy: torch.Tensor,
    target_size: int,
) -> tuple[Image.Image, torch.Tensor, torch.Tensor, tuple[int, int, int, int, float, float]]:
    """Resize preserving aspect ratio, center-pad to square canvas, and transform XYXY boxes identically."""
    orig_w, orig_h = pil_img.size
    params = compute_letterbox_params(orig_w, orig_h, target_size)
    new_w, new_h, pad_left, pad_top, scale_x, scale_y = params

    resized = pil_img.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    canvas.paste(resized, (pad_left, pad_top))

    pixel_mask = torch.zeros((target_size, target_size), dtype=torch.long)
    pixel_mask[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = 1

    if boxes_xyxy.numel() > 0:
        transformed = boxes_xyxy.clone()
        transformed[:, 0] = (transformed[:, 0] * scale_x + pad_left).clamp(float(pad_left), float(pad_left + new_w))
        transformed[:, 1] = (transformed[:, 1] * scale_y + pad_top).clamp(float(pad_top), float(pad_top + new_h))
        transformed[:, 2] = (transformed[:, 2] * scale_x + pad_left).clamp(float(pad_left), float(pad_left + new_w))
        transformed[:, 3] = (transformed[:, 3] * scale_y + pad_top).clamp(float(pad_top), float(pad_top + new_h))
        valid = (transformed[:, 2] - transformed[:, 0] >= 1.0) & (transformed[:, 3] - transformed[:, 1] >= 1.0)
        transformed = transformed[valid]
    else:
        transformed = boxes_xyxy.clone()

    return canvas, pixel_mask, transformed, params


def unletterbox_boxes(boxes_canvas_xyxy: torch.Tensor, orig_h: int, orig_w: int, target_size: int) -> torch.Tensor:
    """Invert centered letterbox resize+pad from canvas XYXY coordinates back to original image pixels."""
    if boxes_canvas_xyxy.numel() == 0:
        return boxes_canvas_xyxy
    _, _, pad_left, pad_top, scale_x, scale_y = compute_letterbox_params(orig_w, orig_h, target_size)
    out = boxes_canvas_xyxy.clone()
    out[:, 0] = ((out[:, 0] - pad_left) / scale_x).clamp(0.0, float(orig_w))
    out[:, 1] = ((out[:, 1] - pad_top) / scale_y).clamp(0.0, float(orig_h))
    out[:, 2] = ((out[:, 2] - pad_left) / scale_x).clamp(0.0, float(orig_w))
    out[:, 3] = ((out[:, 3] - pad_top) / scale_y).clamp(0.0, float(orig_h))
    return out


class HTICUltrasoundCocoDataset(Dataset):
    """COCO detection dataset using identical aspect-preserving letterbox resize+pad across splits."""

    def __init__(
        self,
        img_dir: Path,
        ann_file: Path,
        img_size: int = 640,
        is_train: bool = True,
        use_heavy_aug: bool = True,
    ) -> None:
        self.img_dir = Path(img_dir)
        self.ann_file = Path(ann_file)
        self.img_size = int(img_size)
        self.is_train = bool(is_train)
        self.use_heavy_aug = bool(use_heavy_aug)

        with open(self.ann_file, "r", encoding="utf-8") as f:
            coco_data = json.load(f)

        self.images = coco_data["images"]
        anns_by_img: dict[int, list[dict[str, Any]]] = {img["id"]: [] for img in self.images}
        for ann in coco_data["annotations"]:
            anns_by_img[ann["image_id"]].append(ann)
        self.anns_by_img = anns_by_img

        # Brightness/contrast/blur jitter + subtle ultrasound speckle noise; avoids torchvision HSV int32 indexing bug
        self.photometric_aug = v2.Compose([
            v2.RandomApply([v2.ColorJitter(brightness=0.25, contrast=0.25)], p=0.5),
            v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.25),
        ])
        self._warned_corrupt: set[str] = set()
        self.normalize = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def set_heavy_aug(self, enabled: bool) -> None:
        self.use_heavy_aug = bool(enabled)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        n_imgs = len(self.images)
        max_tries = min(16, n_imgs) if self.is_train else 1
        pil_img = None
        img_info = self.images[idx]
        for attempt in range(max_tries):
            cur_idx = (idx + attempt) % n_imgs
            img_info = self.images[cur_idx]
            img_path = self.img_dir / img_info["file_name"]
            try:
                with Image.open(img_path) as im:
                    pil_img = im.convert("RGB")
                break
            except (UnidentifiedImageError, OSError) as exc:
                key = str(img_path)
                if key not in self._warned_corrupt:
                    self._warned_corrupt.add(key)
                    print(f"[WARN] Skipping corrupt/unreadable image {img_info['file_name']}: {exc}", flush=True)
                if not self.is_train or attempt == max_tries - 1:
                    raise
        assert pil_img is not None
        orig_w, orig_h = pil_img.size

        anns = self.anns_by_img[img_info["id"]]
        boxes_xyxy: list[list[float]] = []
        class_ids: list[int] = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            x1 = max(0.0, float(x))
            y1 = max(0.0, float(y))
            x2 = min(float(orig_w), float(x + w))
            y2 = min(float(orig_h), float(y + h))
            if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                boxes_xyxy.append([x1, y1, x2, y2])
                class_ids.append(int(ann["category_id"]))

        raw_boxes = (
            torch.tensor(boxes_xyxy, dtype=torch.float32)
            if boxes_xyxy
            else torch.zeros((0, 4), dtype=torch.float32)
        )
        labels_tensor = (
            torch.tensor(class_ids, dtype=torch.int64)
            if class_ids
            else torch.zeros((0,), dtype=torch.int64)
        )

        if self.is_train and self.use_heavy_aug:
            # 1) Box-synchronized random horizontal flip
            if random.random() < 0.5:
                pil_img = pil_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if raw_boxes.numel() > 0:
                    flipped = raw_boxes.clone()
                    flipped[:, 0] = float(orig_w) - raw_boxes[:, 2]
                    flipped[:, 2] = float(orig_w) - raw_boxes[:, 0]
                    raw_boxes = flipped

            # 2) Box-synchronized mild scale + translation inside centered canvas (fallback to standard letterbox if any box clips >50%)
            if random.random() < 0.75:
                base_w, base_h, _, _, _, _ = compute_letterbox_params(orig_w, orig_h, self.img_size)
                s_factor = random.uniform(0.85, 1.15)
                scaled_w = max(16, int(round(base_w * s_factor)))
                scaled_h = max(8, int(round(base_h * s_factor)))
                dx = int(round(random.uniform(-0.08, 0.08) * base_w))
                dy = int(round(random.uniform(-0.20, 0.20) * base_h))
                dst_x = (self.img_size - scaled_w) // 2 + dx
                dst_y = (self.img_size - scaled_h) // 2 + dy

                resized = pil_img.resize((scaled_w, scaled_h), resample=Image.Resampling.BILINEAR)
                canvas_cand = Image.new("RGB", (self.img_size, self.img_size), (0, 0, 0))
                canvas_cand.paste(resized, (dst_x, dst_y))

                mask_cand = torch.zeros((self.img_size, self.img_size), dtype=torch.long)
                x_vis0, x_vis1 = max(0, dst_x), min(self.img_size, dst_x + scaled_w)
                y_vis0, y_vis1 = max(0, dst_y), min(self.img_size, dst_y + scaled_h)
                if x_vis1 > x_vis0 and y_vis1 > y_vis0:
                    mask_cand[y_vis0:y_vis1, x_vis0:x_vis1] = 1

                sx = float(scaled_w) / float(orig_w)
                sy = float(scaled_h) / float(orig_h)
                keep_aug = x_vis1 > x_vis0 and y_vis1 > y_vis0
                if raw_boxes.numel() > 0 and keep_aug:
                    aug_boxes = raw_boxes.clone()
                    aug_boxes[:, 0] = (aug_boxes[:, 0] * sx + dst_x).clamp(float(x_vis0), float(x_vis1))
                    aug_boxes[:, 1] = (aug_boxes[:, 1] * sy + dst_y).clamp(float(y_vis0), float(y_vis1))
                    aug_boxes[:, 2] = (aug_boxes[:, 2] * sx + dst_x).clamp(float(x_vis0), float(x_vis1))
                    aug_boxes[:, 3] = (aug_boxes[:, 3] * sy + dst_y).clamp(float(y_vis0), float(y_vis1))
                    orig_scaled_area = (raw_boxes[:, 2] - raw_boxes[:, 0]) * sx * (raw_boxes[:, 3] - raw_boxes[:, 1]) * sy
                    clipped_w = (aug_boxes[:, 2] - aug_boxes[:, 0]).clamp(min=0.0)
                    clipped_h = (aug_boxes[:, 3] - aug_boxes[:, 1]).clamp(min=0.0)
                    clipped_area = clipped_w * clipped_h
                    keep_aug = bool(
                        torch.all(clipped_w >= 2.0)
                        and torch.all(clipped_h >= 2.0)
                        and torch.all(clipped_area >= 0.5 * orig_scaled_area.clamp(min=1.0))
                    )
                else:
                    aug_boxes = raw_boxes.clone()

                if keep_aug:
                    canvas_img, pixel_mask, boxes_canvas_xyxy = canvas_cand, mask_cand, aug_boxes
                else:
                    canvas_img, pixel_mask, boxes_canvas_xyxy, _ = letterbox_resize_and_pad(
                        pil_img, raw_boxes, self.img_size
                    )
            else:
                canvas_img, pixel_mask, boxes_canvas_xyxy, _ = letterbox_resize_and_pad(
                    pil_img, raw_boxes, self.img_size
                )

            # 3) Photometric intensity/blur jitter + optional subtle speckle noise inside valid mask
            img_aug = self.photometric_aug(tv_tensors.Image(canvas_img))
            pixel_values = self.normalize(img_aug)
            if random.random() < 0.35:
                pixel_values = pixel_values + torch.randn_like(pixel_values) * 0.03
            pixel_values = pixel_values * pixel_mask.unsqueeze(0).to(torch.float32)
        else:
            canvas_img, pixel_mask, boxes_canvas_xyxy, _ = letterbox_resize_and_pad(
                pil_img, raw_boxes, self.img_size
            )
            pixel_values = self.normalize(canvas_img) * pixel_mask.unsqueeze(0).to(torch.float32)

        if self.is_train:
            if boxes_canvas_xyxy.numel() > 0:
                scale = float(self.img_size)
                x1, y1, x2, y2 = boxes_canvas_xyxy.unbind(dim=-1)
                cx = ((x1 + x2) * 0.5) / scale
                cy = ((y1 + y2) * 0.5) / scale
                bw = (x2 - x1) / scale
                bh = (y2 - y1) / scale
                boxes_cxcywh = torch.stack([cx, cy, bw, bh], dim=-1).clamp(0.0, 1.0)
                valid = (boxes_cxcywh[:, 2] > 1e-4) & (boxes_cxcywh[:, 3] > 1e-4)
                boxes_cxcywh = boxes_cxcywh[valid]
                labels_tf = labels_tensor[: len(boxes_canvas_xyxy)][valid]
            else:
                boxes_cxcywh = torch.zeros((0, 4), dtype=torch.float32)
                labels_tf = torch.zeros((0,), dtype=torch.int64)

            return pixel_values, pixel_mask, {
                "class_labels": labels_tf,
                "boxes": boxes_cxcywh,
            }

        return pixel_values, pixel_mask, {
            "image_id": int(img_info["id"]),
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
            "boxes_xyxy": raw_boxes,
            "boxes_canvas_xyxy": boxes_canvas_xyxy,
            "labels": labels_tensor,
        }


def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor, dict[str, Any]]],
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    """Stack image tensors, pixel masks, and variable-length detection target dictionaries."""
    pixel_values = torch.stack([item[0] for item in batch], dim=0)
    pixel_masks = torch.stack([item[1] for item in batch], dim=0)
    targets = [item[2] for item in batch]
    return pixel_values, pixel_masks, targets


def wrap_fp32_loss(model: LwDetrForObjectDetection) -> None:
    """Keep LW-DETR criterion and Hungarian matching in FP32 to avoid bfloat16 sigmoid-log NaNs."""
    orig_loss_fn = model.loss_function

    def _to_fp32(val: Any) -> Any:
        if isinstance(val, torch.Tensor) and val.is_floating_point():
            return val.float()
        return val

    def safe_loss_function(
        logits,
        labels,
        device,
        pred_boxes,
        config,
        outputs_class=None,
        outputs_coord=None,
        enc_outputs_class=None,
        enc_outputs_coord=None,
        **kwargs,
    ):
        with torch.amp.autocast("cuda", enabled=False):
            return orig_loss_fn(
                _to_fp32(logits),
                labels,
                device,
                _to_fp32(pred_boxes),
                config,
                _to_fp32(outputs_class),
                _to_fp32(outputs_coord),
                _to_fp32(enc_outputs_class),
                _to_fp32(enc_outputs_coord),
                **kwargs,
            )

    model.loss_function = safe_loss_function


def build_optimizer_and_scheduler(
    model: LwDetrForObjectDetection,
    lr: float,
    backbone_lr: float,
    weight_decay: float,
    total_steps: int,
    warmup_steps: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """Construct AdamW with differential backbone LR, no-decay norm/bias groups, and warmup cosine decay."""
    no_decay_pattern = re.compile(r"(bias|norm|bn|pos_embed|position_embeddings|level_embed)", re.IGNORECASE)
    groups: dict[tuple[str, float, float], list[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_backbone = name.startswith("model.backbone.")
        group_lr = backbone_lr if is_backbone else lr
        group_wd = 0.0 if no_decay_pattern.search(name) else weight_decay
        key = ("backbone" if is_backbone else "head", group_lr, group_wd)
        groups.setdefault(key, []).append(param)

    param_groups = [
        {"params": params, "lr": g_lr, "weight_decay": g_wd, "name": f"{tag}_wd{g_wd}"}
        for (tag, g_lr, g_wd), params in groups.items()
    ]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999))

    warmup = max(1, warmup_steps)
    total = max(warmup + 1, total_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total - warmup))
        progress = min(max(progress, 0.0), 1.0)
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler


def train_one_epoch(
    model: LwDetrForObjectDetection,
    ema: ModelEMA | None,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    grad_accum: int,
    clip_max_norm: float,
    print_freq: int,
    max_steps: int | None = None,
    writer: SummaryWriter | None = None,
    tb_log_freq: int = 20,
) -> dict[str, float]:
    """Run one training epoch with BF16 autocast, gradient accumulation, clipping, and EMA."""
    model.train()
    optimizer.zero_grad(set_to_none=True)

    running_loss = 0.0
    running_ce = 0.0
    running_bbox = 0.0
    running_giou = 0.0
    steps_done = 0
    total_steps_epoch = len(dataloader) if max_steps is None else min(len(dataloader), max_steps)

    t0 = time.time()
    step_t = t0
    torch.cuda.reset_peak_memory_stats(device)

    for step, (pixel_values, pixel_mask, targets) in enumerate(dataloader):
        if max_steps is not None and step >= max_steps:
            break

        pixel_values = pixel_values.to(device, non_blocking=True)
        pixel_mask = pixel_mask.to(device, non_blocking=True)
        labels = [
            {
                "class_labels": t["class_labels"].to(device, non_blocking=True),
                "boxes": t["boxes"].to(device, non_blocking=True),
            }
            for t in targets
        ]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Omit pixel_mask: LwDetrModel assumes top-left padding when computing valid_ratios
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss encountered at epoch {epoch}, step {step}: {loss.item()}")

        scaled_loss = loss / grad_accum
        scaled_loss.backward()

        should_step = ((step + 1) % grad_accum == 0) or ((step + 1) == total_steps_epoch)
        if should_step:
            if clip_max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)

        loss_dict = outputs.loss_dict or {}
        step_loss_val = float(loss.detach().item())
        step_ce_val = float(loss_dict.get("loss_ce", torch.tensor(0.0)).detach().item())
        step_bbox_val = float(loss_dict.get("loss_bbox", torch.tensor(0.0)).detach().item())
        step_giou_val = float(loss_dict.get("loss_giou", torch.tensor(0.0)).detach().item())
        running_loss += step_loss_val
        running_ce += step_ce_val
        running_bbox += step_bbox_val
        running_giou += step_giou_val
        steps_done += 1

        if writer is not None and ((step + 1) % max(1, tb_log_freq) == 0 or (step + 1) == total_steps_epoch or step == 0):
            global_step = (epoch - 1) * total_steps_epoch + step + 1
            writer.add_scalar("train_step/loss", step_loss_val, global_step)
            writer.add_scalar("train_step/loss_avg", running_loss / steps_done, global_step)
            writer.add_scalar("train_step/loss_ce", step_ce_val, global_step)
            writer.add_scalar("train_step/loss_bbox", step_bbox_val, global_step)
            writer.add_scalar("train_step/loss_giou", step_giou_val, global_step)
            writer.add_scalar("train_step/lr_head", float(optimizer.param_groups[-1]["lr"]), global_step)
            writer.add_scalar("train_step/lr_backbone", float(optimizer.param_groups[0]["lr"]), global_step)
            writer.flush()

        if (step + 1) % print_freq == 0 or (step + 1) == total_steps_epoch or step == 0:
            now = time.time()
            avg_it = (now - t0) / max(1, steps_done)
            eta_s = avg_it * max(0, total_steps_epoch - steps_done)
            eta_str = str(datetime.timedelta(seconds=int(eta_s)))
            max_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            head_lr = optimizer.param_groups[-1]["lr"]
            print(
                f"Epoch: [{epoch}/{total_epochs}] [{step + 1:4d}/{total_steps_epoch}] "
                f"eta: {eta_str} lr: {head_lr:.6f} "
                f"loss: {running_loss / steps_done:.4f} "
                f"(ce: {running_ce / steps_done:.4f}, bbox: {running_bbox / steps_done:.4f}, giou: {running_giou / steps_done:.4f}) "
                f"step_t: {now - step_t:.3f}s max_mem: {max_mem:.0f} MiB",
                flush=True,
            )
            step_t = now

    elapsed = time.time() - t0
    peak_mem_mib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    avg_step_sec = float(elapsed / max(1, steps_done))
    head_lr = float(optimizer.param_groups[-1]["lr"])
    backbone_lr = float(optimizer.param_groups[0]["lr"])
    print(
        f"Epoch: [{epoch}/{total_epochs}] Train total time: {datetime.timedelta(seconds=int(elapsed))} "
        f"({avg_step_sec:.3f} s/step, peak_mem: {peak_mem_mib:.0f} MiB)",
        flush=True,
    )
    return {
        "train_loss": running_loss / max(1, steps_done),
        "train_loss_ce": running_ce / max(1, steps_done),
        "train_loss_bbox": running_bbox / max(1, steps_done),
        "train_loss_giou": running_giou / max(1, steps_done),
        "train_lr": head_lr,
        "backbone_lr": backbone_lr,
        "peak_mem_mib": peak_mem_mib,
        "avg_step_sec": avg_step_sec,
        "train_time_sec": elapsed,
    }


@torch.no_grad()
def evaluate_coco(
    model: nn.Module,
    image_processor,
    dataloader: DataLoader,
    ann_file: Path,
    device: torch.device,
    validator_cls,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate model using FasterCocoEvaluator (COCO AP/AR) and D-FINE Validator (P/R/F1/IoU)."""
    model.eval()
    coco_gt = COCO(str(ann_file))
    coco_evaluator = FasterCocoEvaluator(coco_gt, ["bbox"])

    gt_list: list[dict[str, torch.Tensor]] = []
    pred_list: list[dict[str, torch.Tensor]] = []
    eval_cfg = copy.copy(model.config)
    eval_cfg.group_detr = 1
    val_loss_sum = 0.0
    val_ce_sum = 0.0
    val_bbox_sum = 0.0
    val_giou_sum = 0.0
    val_batches = 0
    t0 = time.time()
    total_batches = len(dataloader) if max_batches is None else min(len(dataloader), max_batches)

    for step, (pixel_values, pixel_mask, targets) in enumerate(dataloader):
        if max_batches is not None and step >= max_batches:
            break

        pixel_values = pixel_values.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(pixel_values=pixel_values)

        # Keep post-processing and validation loss computation in FP32
        outputs_fp32 = copy.copy(outputs)
        outputs_fp32.logits = outputs.logits.float()
        outputs_fp32.pred_boxes = outputs.pred_boxes.float()

        canvas_size = int(pixel_values.shape[-1])
        scale = float(canvas_size)
        val_labels = []
        for t in targets:
            bx = t["boxes_canvas_xyxy"].to(device, non_blocking=True)
            if bx.numel() > 0:
                x1, y1, x2, y2 = bx.unbind(dim=-1)
                cxcywh = torch.stack(
                    [((x1 + x2) * 0.5) / scale, ((y1 + y2) * 0.5) / scale, (x2 - x1) / scale, (y2 - y1) / scale],
                    dim=-1,
                ).clamp(0.0, 1.0)
            else:
                cxcywh = torch.zeros((0, 4), dtype=torch.float32, device=device)
            val_labels.append({
                "class_labels": t["labels"].to(device, non_blocking=True),
                "boxes": cxcywh,
            })

        outputs_class, outputs_coord = None, None
        if eval_cfg.auxiliary_loss and outputs.intermediate_hidden_states is not None:
            inter_h = outputs.intermediate_hidden_states
            inter_delta = model.bbox_embed(inter_h)
            outputs_coord = refine_bboxes(outputs.intermediate_reference_points, inter_delta)
            outputs_class = model.class_embed(inter_h)

        v_loss, v_loss_dict, _ = model.loss_function(
            outputs_fp32.logits,
            val_labels,
            device,
            outputs_fp32.pred_boxes,
            eval_cfg,
            outputs_class,
            outputs_coord,
            outputs.enc_outputs_class,
            outputs.enc_outputs_coord_logits,
        )
        if not torch.isfinite(v_loss):
            raise RuntimeError(f"Non-finite validation loss at val step {step}: {v_loss.item()}")
        val_loss_sum += float(v_loss.item())
        val_ce_sum += float(v_loss_dict.get("loss_ce", torch.tensor(0.0)).item())
        val_bbox_sum += float(v_loss_dict.get("loss_bbox", torch.tensor(0.0)).item())
        val_giou_sum += float(v_loss_dict.get("loss_giou", torch.tensor(0.0)).item())
        val_batches += 1

        canvas_sizes = torch.full((len(targets), 2), canvas_size, dtype=torch.int64, device=device)
        results_canvas = image_processor.post_process_object_detection(
            outputs_fp32, threshold=0.0, target_sizes=canvas_sizes, top_k=300
        )

        results = []
        for t, r in zip(targets, results_canvas):
            orig_h, orig_w = int(t["orig_size"][0].item()), int(t["orig_size"][1].item())
            unpadded_boxes = unletterbox_boxes(r["boxes"], orig_h=orig_h, orig_w=orig_w, target_size=canvas_size)
            results.append({
                "scores": r["scores"],
                "labels": r["labels"],
                "boxes": unpadded_boxes,
            })

        res_dict = {t["image_id"]: r for t, r in zip(targets, results)}
        coco_evaluator.update(res_dict)

        for t, r in zip(targets, results):
            gt_list.append({
                "boxes": t["boxes_xyxy"].to(device),
                "labels": t["labels"].to(device),
            })
            pred_list.append({
                "boxes": r["boxes"].detach(),
                "labels": r["labels"].detach(),
                "scores": r["scores"].detach(),
            })

        if (step + 1) % 50 == 0 or (step + 1) == total_batches:
            print(f"Val: [{step + 1:4d}/{total_batches}] elapsed: {time.time() - t0:.1f}s", flush=True)

    f1_metrics: dict[str, Any] = {}
    if validator_cls is not None:
        f1_metrics = validator_cls(gt_list, pred_list, conf_thresh=0.5, iou_thresh=0.5).compute_metrics()
        print(f"Metrics: {make_json_serializable(f1_metrics)}", flush=True)

    with contextlib.redirect_stdout(io.StringIO()) if max_batches is not None else contextlib.nullcontext():
        coco_evaluator.synchronize_between_processes()
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = coco_evaluator.coco_eval["bbox"].stats
    stats_list = [float(x) for x in stats] if stats is not None else [0.0] * 12

    return {
        "coco_stats": stats_list,
        "val_loss": val_loss_sum / max(1, val_batches),
        "val_loss_ce": val_ce_sum / max(1, val_batches),
        "val_loss_bbox": val_bbox_sum / max(1, val_batches),
        "val_loss_giou": val_giou_sum / max(1, val_batches),
        "map_50_95": stats_list[0],
        "map_50": stats_list[1],
        "map_75": stats_list[2],
        "ar_100": stats_list[8],
        "f1": float(f1_metrics.get("f1", 0.0)),
        "precision": float(f1_metrics.get("precision", 0.0)),
        "recall": float(f1_metrics.get("recall", 0.0)),
        "iou": float(f1_metrics.get("iou", 0.0)),
        "TPs": int(f1_metrics.get("TPs", 0)),
        "FPs": int(f1_metrics.get("FPs", 0)),
        "FNs": int(f1_metrics.get("FNs", 0)),
        "val_time_sec": time.time() - t0,
    }


def ensure_progress_log_header(progress_log: Path, args: argparse.Namespace) -> None:
    """Create markdown epoch log header on first run if absent."""
    if progress_log.exists():
        return
    header = (
        "# LW-DETR Medium — Patient-Split Training Log\n\n"
        f"- **Model:** `AnnaZhang/lwdetr_medium_60e_coco` (`LwDetrForObjectDetection`, `num_labels=1`)\n"
        f"- **Config:** `epochs={args.epochs}`, `stop_aug_epoch={args.stop_aug_epoch}`, "
        f"`batch_size={args.batch_size} x {args.grad_accum} (eff={args.batch_size * args.grad_accum})`, "
        f"`img_size={args.img_size}`, `lr={args.lr}`, `backbone_lr={args.backbone_lr}`, `BF16 + EMA`\n"
        f"- **GPU:** `{torch.cuda.get_device_name(0)}`\n\n"
        "| Epoch | LR (Head/BB) | Train Loss | Val Loss | Val mAP@50:95 | Val mAP@50 | Val mAP@75 | Precision | Recall | F1 | Peak VRAM | Speed | Timestamp |\n"
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
    )
    progress_log.write_text(header, encoding="utf-8")


def append_epoch_markdown(progress_log: Path, epoch: int, total_epochs: int, tr: dict[str, float], val: dict[str, Any]) -> None:
    """Append one completed epoch row to markdown progress table."""
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    row = (
        f"| {epoch}/{total_epochs} | "
        f"{tr['train_lr']:.2e} / {tr['backbone_lr']:.2e} | "
        f"{tr['train_loss']:.4f} | {val['val_loss']:.4f} | "
        f"{val['map_50_95'] * 100:.2f}% | {val['map_50'] * 100:.2f}% | {val['map_75'] * 100:.2f}% | "
        f"{val['precision'] * 100:.2f}% | {val['recall'] * 100:.2f}% | {val['f1'] * 100:.2f}% | "
        f"{tr['peak_mem_mib']:.0f} MiB | {tr['avg_step_sec']:.3f}s/it | "
        f"{ts} |\n"
    )
    with open(progress_log, "a", encoding="utf-8") as f:
        f.write(row)


def log_epoch_to_tensorboard(
    writer: SummaryWriter,
    epoch: int,
    tr: dict[str, Any],
    val: dict[str, Any],
) -> None:
    """Write epoch-level training losses, validation losses, LR, and detection metrics to TensorBoard."""
    for key in ("train_loss", "train_loss_ce", "train_loss_bbox", "train_loss_giou"):
        if key in tr:
            writer.add_scalar(f"epoch/{key}", float(tr[key]), epoch)
    if "train_lr" in tr:
        writer.add_scalar("epoch/lr_head", float(tr["train_lr"]), epoch)
    if "backbone_lr" in tr:
        writer.add_scalar("epoch/lr_backbone", float(tr["backbone_lr"]), epoch)

    for key in ("val_loss", "val_loss_ce", "val_loss_bbox", "val_loss_giou"):
        if key in val:
            writer.add_scalar(f"epoch/{key}", float(val[key]), epoch)

    for key in ("map_50_95", "map_50", "map_75", "ar_100", "precision", "recall", "f1", "iou"):
        if key in val:
            writer.add_scalar(f"metrics/{key}", float(val[key]), epoch)
    for key in ("TPs", "FPs", "FNs"):
        if key in val:
            writer.add_scalar(f"metrics/{key}", float(val[key]), epoch)
    writer.flush()


def backfill_tensorboard_from_log(writer: SummaryWriter, json_log: Path, up_to_epoch: int) -> int:
    """Populate TensorBoard with deduplicated latest epoch records (1..up_to_epoch) from log.txt."""
    latest_by_ep: dict[int, dict[str, Any]] = {}
    with open(json_log, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            ep = int(entry.get("epoch", 0))
            if 1 <= ep <= up_to_epoch and "val" in entry:
                latest_by_ep[ep] = entry
    for ep in sorted(latest_by_ep):
        entry = latest_by_ep[ep]
        log_epoch_to_tensorboard(writer, ep, entry, entry["val"])
    return len(latest_by_ep)


def save_checkpoint(
    path: Path,
    model: LwDetrForObjectDetection,
    ema: ModelEMA | None,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    epoch: int,
    best_stat: dict[str, Any],
) -> None:
    """Persist training state and verify finite tensors & reload integrity."""
    msd = model.state_dict()
    for k, v in msd.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point() and not torch.isfinite(v).all():
            raise RuntimeError(f"Non-finite parameter tensor {k} before saving {path}")

    payload = {
        "model": msd,
        "ema": ema.state_dict() if ema is not None else None,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "best_stat": best_stat,
    }
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())

    reloaded = torch.load(tmp_path, map_location="cpu", weights_only=False)
    required_keys = {"model", "ema", "optimizer", "scheduler", "epoch", "best_stat"}
    if not required_keys.issubset(reloaded.keys()) or int(reloaded["epoch"]) != int(epoch):
        raise RuntimeError(f"Checkpoint integrity verification failed for {tmp_path}")
    del reloaded
    os.replace(tmp_path, path)
    print(f"Checkpoint saved & verified: {path.name} ({path.stat().st_size / (1024**2):.1f} MiB, epoch={epoch})", flush=True)


def parse_args() -> argparse.Namespace:
    lwdetr_root = Path(__file__).resolve().parent
    repo_root = lwdetr_root.parents[1]
    parser = argparse.ArgumentParser(description="Train LW-DETR Medium on HTIC patient-split dataset")
    parser.add_argument("--model-dir", type=Path, default=lwdetr_root / "pretrained" / "lwdetr_medium_60e_coco")
    parser.add_argument("--img-dir", type=Path, default=repo_root / "images")
    parser.add_argument("--train-ann", type=Path, default=repo_root / "annotations" / "instances_train_patient_split.json")
    parser.add_argument("--val-ann", type=Path, default=repo_root / "annotations" / "instances_val_patient_split.json")
    parser.add_argument("--test-ann", type=Path, default=repo_root / "annotations" / "instances_test_patient_split.json")
    parser.add_argument("--output-dir", type=Path, default=lwdetr_root / "output" / "lwdetr_medium_patient_split")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--stop-aug-epoch", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--clip-max-norm", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--print-freq", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default="auto", help="'auto' resumes output_dir/last.pth if present")
    parser.add_argument(
        "--override-opt",
        action="store_true",
        help="When resuming, apply current --lr, --backbone-lr, and --weight-decay instead of checkpoint values",
    )
    parser.add_argument(
        "--reset-ema",
        action="store_true",
        help="When resuming, reinitialize EMA weights from the resumed model state",
    )
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--eval-split", choices=("val", "test"), default="test")
    parser.add_argument("--tb-dir", type=Path, default=None, help="TensorBoard log directory (defaults to output_dir/tensorboard)")
    parser.add_argument("--tb-log-freq", type=int, default=20, help="Write live step scalars to TensorBoard every N steps")
    parser.add_argument("--no-tensorboard", action="store_true", help="Disable TensorBoard scalar logging")
    parser.add_argument("--no-pin-memory", action="store_true", help="Disable CUDA pinned host memory in DataLoader")
    parser.add_argument("--smoke-test", action="store_true", help="Run 3 train steps + 3 val batches and exit")
    parser.add_argument("--viz-check", type=int, default=0, help="Render N annotation-check panels across splits and exit")
    return parser.parse_args()


def run_viz_check(args: argparse.Namespace) -> None:
    """Save visual comparisons of original vs letterboxed annotations and verify box round-trip accuracy."""
    n_samples = max(20, int(args.viz_check))
    rng = random.Random(args.seed)
    viz_dir = args.output_dir / "viz_check"
    viz_dir.mkdir(parents=True, exist_ok=True)

    splits = [
        ("train", HTICUltrasoundCocoDataset(args.img_dir, args.train_ann, img_size=args.img_size, is_train=True, use_heavy_aug=False)),
        ("val", HTICUltrasoundCocoDataset(args.img_dir, args.val_ann, img_size=args.img_size, is_train=False)),
    ]

    chosen: list[tuple[str, HTICUltrasoundCocoDataset, int]] = []
    half = n_samples // 2
    for split_name, ds in splits:
        pos_idxs = [i for i, im in enumerate(ds.images) if len(ds.anns_by_img[im["id"]]) > 0]
        neg_idxs = [i for i, im in enumerate(ds.images) if len(ds.anns_by_img[im["id"]]) == 0]
        n_neg = max(2, half // 3)
        n_pos = half - n_neg
        for i in rng.sample(pos_idxs, min(n_pos, len(pos_idxs))):
            chosen.append((split_name, ds, i))
        for i in rng.sample(neg_idxs, min(n_neg, len(neg_idxs))):
            chosen.append((split_name, ds, i))

    while len(chosen) < n_samples:
        sp_name, ds = splits[len(chosen) % 2]
        chosen.append((sp_name, ds, rng.randrange(len(ds))))

    mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    max_err = 0.0
    pos_count = 0
    neg_count = 0
    val_ds_ref = splits[1][1]

    for k, (split_name, ds, idx) in enumerate(chosen, start=1):
        img_info = ds.images[idx]
        with Image.open(ds.img_dir / img_info["file_name"]) as im:
            orig_pil = im.convert("RGB")
        orig_w, orig_h = orig_pil.size
        anns = ds.anns_by_img[img_info["id"]]

        px, pmask, target = ds[idx]
        if split_name == "train":
            cxcywh = target["boxes"]
            if cxcywh.numel() > 0:
                s = float(args.img_size)
                cx, cy, bw, bh = cxcywh.unbind(dim=-1)
                canvas_boxes = torch.stack(
                    [(cx - 0.5 * bw) * s, (cy - 0.5 * bh) * s, (cx + 0.5 * bw) * s, (cy + 0.5 * bh) * s],
                    dim=-1,
                )
            else:
                canvas_boxes = torch.zeros((0, 4), dtype=torch.float32)
            raw_gt = torch.tensor(
                [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns],
                dtype=torch.float32,
            ) if anns else torch.zeros((0, 4), dtype=torch.float32)
            # Confirm identical pixel/mask geometry under eval branch
            eval_px = val_ds_ref.normalize
            c_img_eval, c_mask_eval, c_boxes_eval, _ = letterbox_resize_and_pad(orig_pil, raw_gt, args.img_size)
            assert torch.equal(pmask, c_mask_eval)
            assert torch.allclose(px, eval_px(c_img_eval) * c_mask_eval.unsqueeze(0).to(torch.float32), atol=1e-5)
            if raw_gt.numel() > 0:
                assert torch.allclose(canvas_boxes, c_boxes_eval, atol=1e-4)
        else:
            canvas_boxes = target["boxes_canvas_xyxy"]
            raw_gt = target["boxes_xyxy"]

        roundtrip = unletterbox_boxes(canvas_boxes, orig_h=orig_h, orig_w=orig_w, target_size=args.img_size)
        if raw_gt.numel() > 0:
            err = float((roundtrip - raw_gt).abs().max().item())
            max_err = max(max_err, err)
            pos_count += 1
        else:
            err = 0.0
            neg_count += 1

        new_w, new_h, pad_left, pad_top, _, _ = compute_letterbox_params(orig_w, orig_h, args.img_size)
        assert int(pmask.sum().item()) == new_w * new_h, f"Mask area mismatch for {img_info['file_name']}"

        # Render comparison image: original on top (width=orig_w scaled to 640), 640x640 letterbox below
        vis_rgb = ((px * std_t + mean_t).clamp(0.0, 1.0) * 255.0).byte().permute(1, 2, 0).numpy()
        canvas_pil = Image.fromarray(vis_rgb)

        top_scale = float(args.img_size) / float(orig_w)
        top_h = max(1, int(round(orig_h * top_scale)))
        top_pil = orig_pil.resize((args.img_size, top_h), resample=Image.Resampling.BILINEAR)

        draw_top = ImageDraw.Draw(top_pil)
        for bx in raw_gt.tolist():
            draw_top.rectangle([bx[0] * top_scale, bx[1] * top_scale, bx[2] * top_scale, bx[3] * top_scale], outline=(0, 255, 0), width=2)
        draw_top.text((6, 4), f"{split_name} | orig {orig_w}x{orig_h} | boxes={len(raw_gt)}", fill=(255, 255, 0))

        draw_bot = ImageDraw.Draw(canvas_pil)
        draw_bot.rectangle([pad_left, pad_top, pad_left + new_w - 1, pad_top + new_h - 1], outline=(255, 200, 0), width=1)
        for bx in canvas_boxes.tolist():
            draw_bot.rectangle(bx, outline=(0, 255, 0), width=2)
        draw_bot.text(
            (6, 6),
            f"letterbox {args.img_size}x{args.img_size} (content {new_w}x{new_h}, pad_top={pad_top}) | roundtrip_err={err:.4f}px",
            fill=(0, 255, 255),
        )

        panel = Image.new("RGB", (args.img_size, top_h + 4 + args.img_size), (32, 32, 32))
        panel.paste(top_pil, (0, 0))
        panel.paste(canvas_pil, (0, top_h + 4))
        panel.save(viz_dir / f"viz_{k:02d}_{split_name}_boxes{len(raw_gt)}_id{img_info['id']}.png")

    print(
        f"Viz check PASSED: saved {len(chosen)} panels ({pos_count} with boxes, {neg_count} zero-box frames) "
        f"to {viz_dir} | max round-trip box error = {max_err:.6f} px",
        flush=True,
    )


class TeeStream:
    """Duplicate stream output to both original stream and an unbuffered log file."""

    def __init__(self, orig_stream, log_file) -> None:
        self.orig = orig_stream
        self.log = log_file

    def write(self, data: str) -> int:
        self.orig.write(data)
        self.log.write(data)
        if "\n" in data:
            self.flush()
        return len(data)

    def flush(self) -> None:
        self.orig.flush()
        self.log.flush()

    def isatty(self) -> bool:
        """Keep ANSI color codes disabled so console log stays plain text."""
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.orig, name)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    if args.viz_check > 0:
        run_viz_check(args)
        return

    if not args.smoke_test and not args.test_only:
        log_f = open(args.output_dir / "train_console.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = TeeStream(sys.stdout, log_f)
        sys.stderr = TeeStream(sys.stderr, log_f)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for LW-DETR training.")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"Using device: {torch.cuda.get_device_name(0)}", flush=True)
    image_processor = AutoImageProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    model = LwDetrForObjectDetection.from_pretrained(
        str(args.model_dir),
        num_labels=1,
        id2label={0: "artery"},
        label2id={"artery": 0},
        ignore_mismatched_sizes=True,
        use_kernels=False,
        local_files_only=True,
    ).to(device)
    wrap_fp32_loss(model)

    validator_cls = load_dfine_validator(repo_root)

    if args.test_only:
        ann = args.test_ann if args.eval_split == "test" else args.val_ann
        ckpt_path = args.output_dir / "best_lwdetr_medium.pth"
        if not ckpt_path.exists():
            ckpt_path = args.output_dir / "last.pth"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state = ckpt["ema"]["module"] if ckpt.get("ema") else ckpt["model"]
            model.load_state_dict(state)
            print(f"Loaded checkpoint for evaluation: {ckpt_path}", flush=True)
        eval_ds = HTICUltrasoundCocoDataset(args.img_dir, ann, img_size=args.img_size, is_train=False)
        eval_loader = DataLoader(
            eval_ds,
            batch_size=args.val_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=collate_fn,
        )
        res = evaluate_coco(model, image_processor, eval_loader, ann, device, validator_cls)
        print(f"[{args.eval_split.upper()}] Result: {json.dumps(make_json_serializable(res), indent=2)}", flush=True)
        return

    train_ds = HTICUltrasoundCocoDataset(args.img_dir, args.train_ann, img_size=args.img_size, is_train=True, use_heavy_aug=True)
    val_ds = HTICUltrasoundCocoDataset(args.img_dir, args.val_ann, img_size=args.img_size, is_train=False)

    num_workers = 0 if args.smoke_test else args.num_workers
    use_pin_memory = (num_workers > 0) and (not args.no_pin_memory)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        persistent_workers=num_workers > 0,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        collate_fn=collate_fn,
    )

    opt_steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_opt_steps = args.epochs * opt_steps_per_epoch
    optimizer, scheduler = build_optimizer_and_scheduler(
        model,
        lr=args.lr,
        backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay,
        total_steps=total_opt_steps,
        warmup_steps=args.warmup_steps,
    )
    ema = ModelEMA(model, decay=args.ema_decay, warmups=2000)

    start_epoch = 1
    best_stat: dict[str, Any] = {"epoch": 0, "map_50_95": -1.0}

    if args.resume and not args.smoke_test:
        resume_path = (args.output_dir / "last.pth") if args.resume == "auto" else Path(args.resume)
        if resume_path.exists():
            ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"])
            if args.reset_ema:
                ema = ModelEMA(model, decay=args.ema_decay, warmups=2000)
                print("Reset EMA weights from resumed model state (--reset-ema).", flush=True)
            elif ckpt.get("ema") is not None:
                ema.load_state_dict(ckpt["ema"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            if args.override_opt:
                scheduler.base_lrs = []
                for pg in optimizer.param_groups:
                    name = str(pg.get("name", ""))
                    is_bb = name.startswith("backbone")
                    no_wd = name.endswith("_wd0.0")
                    base_lr = args.backbone_lr if is_bb else args.lr
                    pg["initial_lr"] = base_lr
                    pg["weight_decay"] = 0.0 if no_wd else args.weight_decay
                    scheduler.base_lrs.append(base_lr)
                for pg, lr_val in zip(optimizer.param_groups, scheduler.get_lr()):
                    pg["lr"] = lr_val
                scheduler._last_lr = [pg["lr"] for pg in optimizer.param_groups]
                print(
                    f"Applied --override-opt: head_lr={args.lr:.2e}, backbone_lr={args.backbone_lr:.2e}, "
                    f"weight_decay={args.weight_decay:.2e} (current step lr={scheduler._last_lr[-1]:.2e})",
                    flush=True,
                )
            start_epoch = int(ckpt["epoch"]) + 1
            best_stat = ckpt.get("best_stat", best_stat)
            print(f"Resumed from {resume_path} at epoch {start_epoch}/{args.epochs} (best mAP={best_stat['map_50_95']:.4f})", flush=True)

    if args.smoke_test:
        print("Running LW-DETR Medium smoke test (3 train steps + 3 val batches)...", flush=True)
        tr = train_one_epoch(
            model, ema, train_loader, optimizer, scheduler, device,
            epoch=1, total_epochs=1, grad_accum=1, clip_max_norm=args.clip_max_norm,
            print_freq=1, max_steps=3,
        )
        val = evaluate_coco(model, image_processor, val_loader, args.val_ann, device, validator_cls, max_batches=3)
        print("Smoke test PASSED:", json.dumps({"train": tr, "val": val}, indent=2), flush=True)
        return

    progress_log = args.output_dir / "epoch_progress_log.md"
    json_log = args.output_dir / "log.txt"
    ensure_progress_log_header(progress_log, args)

    writer: SummaryWriter | None = None
    if not args.no_tensorboard:
        from torch.utils.tensorboard import SummaryWriter as _SummaryWriter

        tb_dir = args.tb_dir if args.tb_dir is not None else (args.output_dir / "tensorboard")
        tb_dir.mkdir(parents=True, exist_ok=True)
        existing_events = list(tb_dir.glob("events.out.tfevents.*"))
        writer = SummaryWriter(log_dir=str(tb_dir))
        writer = _SummaryWriter(log_dir=str(tb_dir))
        if not existing_events and json_log.exists() and start_epoch > 1:
            backfilled = backfill_tensorboard_from_log(writer, json_log, up_to_epoch=start_epoch - 1)
            if backfilled > 0:
                print(f"TensorBoard backfilled {backfilled} completed epoch(s) from {json_log.name} into {tb_dir}", flush=True)
        print(f"TensorBoard logging active: {tb_dir}", flush=True)

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            if epoch > args.stop_aug_epoch:
                train_ds.set_heavy_aug(False)

            tr_stats = train_one_epoch(
                model,
                ema,
                train_loader,
                optimizer,
                scheduler,
                device,
                epoch=epoch,
                total_epochs=args.epochs,
                grad_accum=args.grad_accum,
                clip_max_norm=args.clip_max_norm,
                print_freq=args.print_freq,
                writer=writer,
                tb_log_freq=args.tb_log_freq,
            )

            # Save last.pth before validation just in case validation is interrupted
            save_checkpoint(args.output_dir / "last.pth", model, ema, optimizer, scheduler, epoch, best_stat)

            val_stats = evaluate_coco(ema.module, image_processor, val_loader, args.val_ann, device, validator_cls)

            is_best = val_stats["map_50_95"] > float(best_stat["map_50_95"])
            if is_best:
                best_stat = {"epoch": epoch, "map_50_95": val_stats["map_50_95"]}
                save_checkpoint(args.output_dir / "best_lwdetr_medium.pth", model, ema, optimizer, scheduler, epoch, best_stat)
                hf_dir = args.output_dir / "hf_best"
                ema.module.save_pretrained(hf_dir)
                image_processor.save_pretrained(hf_dir)
                print(f"New best checkpoint saved at epoch {epoch}: mAP@50:95={val_stats['map_50_95']*100:.2f}%", flush=True)

            # Re-save last.pth with updated best_stat
            save_checkpoint(args.output_dir / "last.pth", model, ema, optimizer, scheduler, epoch, best_stat)

            log_entry = {
                "epoch": epoch,
                **tr_stats,
                "val": make_json_serializable(val_stats),
                "best_stat": best_stat,
            }
            with open(json_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")

            if writer is not None:
                log_epoch_to_tensorboard(writer, epoch, tr_stats, val_stats)

            append_epoch_markdown(progress_log, epoch, args.epochs, tr_stats, val_stats)
            print(
                f"Epoch [{epoch}/{args.epochs}] Summary: "
                f"train_loss={tr_stats['train_loss']:.4f} | val_loss={val_stats['val_loss']:.4f} | "
                f"lr={tr_stats['train_lr']:.2e} | "
                f"mAP@50:95={val_stats['map_50_95']*100:.2f}% | "
                f"mAP@50={val_stats['map_50']*100:.2f}% | "
                f"P={val_stats['precision']*100:.2f}% R={val_stats['recall']*100:.2f}% F1={val_stats['f1']*100:.2f}% | "
                f"best={best_stat['map_50_95']*100:.2f}% (ep {best_stat['epoch']})",
                flush=True,
            )
    finally:
        if writer is not None:
            writer.flush()
            writer.close()


if __name__ == "__main__":
    main()
