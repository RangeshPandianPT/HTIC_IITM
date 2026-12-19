"""
Official TinyFormer-S-PBM Model Integration
===========================================
Wraps the official `mmpmmpmmpjosh/TinyFormer` (revision 9075d9f) implementation:
  - Backbone: DINOv3SSAs_4Scale (vit_tiny, embed_dim=192, Spatial Semantic Adapter)
  - Neck/Encoder: HybridEncoder_4Scale (Parallel Bi-fusion Module / PBM)
  - Decoder: DEIMTransformer (4-layer DETR decoder, NMS-free set prediction)
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .utils import (
    PACKAGE_ROOT,
    ensure_official_repo_on_path,
    load_yaml,
    resolve_path,
    save_yaml,
)


def build_official_runtime_config(
    model_cfg_path: Path,
    dataset_cfg_path: Optional[Path] = None,
    output_yaml_path: Optional[Path] = None,
    eval_split: str = "val",
) -> Path:
    """
    Compiles `tinyformer_s_pbm.yaml` + `dataset_config.yaml` into a YAML config
    compatible with `TinyFormer/engine/core/YAMLConfig`.
    """
    m_cfg = load_yaml(model_cfg_path)
    ds_path = dataset_cfg_path or resolve_path(m_cfg["dataset"]["config_path"], PACKAGE_ROOT)
    d_cfg = load_yaml(ds_path)

    repo_dir = resolve_path(m_cfg["official_repo"]["repo_dir"], PACKAGE_ROOT)
    base_cfg_rel = m_cfg["official_repo"]["base_config"]
    base_cfg_abs = (repo_dir / base_cfg_rel).resolve()
    if not base_cfg_abs.is_file():
        raise FileNotFoundError(f"Official base config not found: {base_cfg_abs}")

    images_dir = resolve_path(d_cfg["paths"]["images_dir"], PACKAGE_ROOT)
    train_json = resolve_path(d_cfg["paths"]["train_coco_json"], PACKAGE_ROOT)
    val_json = resolve_path(
        d_cfg["paths"]["test_coco_json"] if eval_split == "test" else d_cfg["paths"]["val_coco_json"],
        PACKAGE_ROOT,
    )

    tr = m_cfg["training"]
    sch = m_cfg["scheduler"]
    ckpt_dir = resolve_path(m_cfg["checkpoint"]["dir"], PACKAGE_ROOT)
    out_dir = resolve_path(m_cfg["logging"]["outputs_dir"], PACKAGE_ROOT)
    backbone_weights = resolve_path(m_cfg["model"]["backbone_weights_path"], PACKAGE_ROOT)

    epochs = int(tr["epochs"])
    no_aug_epoch = int(sch.get("no_aug_epoch", 12))
    stop_epoch = max(1, epochs - no_aug_epoch)
    flat_epoch = int(sch.get("flat_epoch", max(1, epochs // 2)))
    matcher_change_epoch = max(1, int(epochs * 0.75))

    compiled = {
        "__include__": [base_cfg_abs.as_posix()],
        "output_dir": out_dir.as_posix(),
        "summary_dir": resolve_path(m_cfg["logging"]["logs_dir"], PACKAGE_ROOT).as_posix(),
        "print_freq": int(m_cfg["logging"].get("print_freq", 50)),
        "checkpoint_freq": int(m_cfg["checkpoint"].get("save_every", 10)),
        "sync_bn": False,
        "use_amp": bool(tr.get("mixed_precision", True)),
        "use_ema": True,
        "num_classes": int(m_cfg["model"].get("num_classes", 1)),
        "remap_mscoco_category": False,
        "epoches": epochs,
        "flat_epoch": flat_epoch,
        "no_aug_epoch": no_aug_epoch,
        "warmup_iter": int(sch.get("warmup_iter", 2000)),
        "lr_gamma": float(sch.get("lr_gamma", 0.5)),
        "clip_max_norm": float(tr.get("gradient_clipping", 0.1)),
        "DINOv3SSAs_4Scale": {
            "weights_path": backbone_weights.as_posix() if backbone_weights.is_file() else None,
        },
        "optimizer": {
            "type": tr.get("optimizer", "AdamW"),
            "lr": float(tr.get("learning_rate", 0.0005)),
            "weight_decay": float(tr.get("weight_decay", 0.0001)),
            "params": [
                {"params": "^(?=.*.dinov3)(?!.*(?:norm|bn|bias)).*$", "lr": float(tr.get("backbone_learning_rate", 0.000025))},
                {"params": "^(?=.*.dinov3)(?=.*(?:norm|bn|bias)).*$", "lr": float(tr.get("backbone_learning_rate", 0.000025)), "weight_decay": 0.0},
                {"params": "^(?=.*(?:sda|encoder|decoder))(?=.*(?:norm|bn|bias)).*$", "weight_decay": 0.0},
            ],
        },
        "train_dataloader": {
            "total_batch_size": int(tr.get("batch_size", 16)),
            "num_workers": int(tr.get("workers", 8)),
            "dataset": {
                "img_folder": images_dir.as_posix(),
                "ann_file": train_json.as_posix(),
                "transforms": {"policy": {"epoch": [4, flat_epoch, stop_epoch]}},
            },
            "collate_fn": {
                "mixup_epochs": [4, flat_epoch],
                "stop_epoch": stop_epoch,
                "copyblend_epochs": [4, stop_epoch],
            },
        },
        "val_dataloader": {
            "total_batch_size": int(tr.get("batch_size", 16)),
            "num_workers": int(tr.get("workers", 8)),
            "dataset": {
                "img_folder": images_dir.as_posix(),
                "ann_file": val_json.as_posix(),
            },
        },
        "DEIMCriterion": {
            "matcher": {
                "matcher_change_epoch": matcher_change_epoch,
            }
        },
    }

    target_yaml = output_yaml_path or (out_dir / "compiled_tinyformer_s_pbm.yml")
    save_yaml(compiled, target_yaml)
    return target_yaml


def load_official_yaml_config(
    compiled_yaml_path: Path,
    repo_dir: Optional[Path] = None,
    resume_path: Optional[str] = None,
    tuning_path: Optional[str] = None,
):
    """Loads TinyFormer's official `YAMLConfig` from a compiled YAML file."""
    ensure_official_repo_on_path(repo_dir)
    from engine.core import YAMLConfig  # type: ignore

    kwargs: Dict[str, Any] = {}
    if resume_path:
        kwargs["resume"] = resume_path
    if tuning_path:
        kwargs["tuning"] = tuning_path
    return YAMLConfig(str(compiled_yaml_path), **kwargs)


def build_tinyformer_model(
    model_cfg_path: Path,
    checkpoint_path: Optional[Path] = None,
    device: str = "cuda",
    eval_mode: bool = True,
) -> Tuple[nn.Module, nn.Module, Any]:
    """
    Instantiates the official TinyFormer-S-PBM model and PostProcessor.
    Returns `(model, postprocessor, yaml_cfg)`.
    """
    m_cfg = load_yaml(model_cfg_path)
    repo_dir = resolve_path(m_cfg["official_repo"]["repo_dir"], PACKAGE_ROOT)
    compiled_yaml = build_official_runtime_config(model_cfg_path)
    cfg = load_official_yaml_config(compiled_yaml, repo_dir=repo_dir)

    model = cfg.model
    postprocessor = cfg.postprocessor

    if checkpoint_path is not None:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        if "ema" in state and isinstance(state["ema"], dict) and "module" in state["ema"]:
            weights = state["ema"]["module"]
        elif "model" in state:
            weights = state["model"]
        else:
            weights = state
        missing, unexpected = model.load_state_dict(weights, strict=False)
        if missing:
            print(f"[TinyFormer] Warning: {len(missing)} missing keys when loading {checkpoint_path.name}")
        if unexpected:
            print(f"[TinyFormer] Warning: {len(unexpected)} unexpected keys when loading {checkpoint_path.name}")

    target_device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model.to(target_device)
    postprocessor.to(target_device)
    if eval_mode:
        model.eval()
        postprocessor.eval()
    return model, postprocessor, cfg
