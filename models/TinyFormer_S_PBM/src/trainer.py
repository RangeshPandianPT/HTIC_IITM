"""
Training Orchestrator for TinyFormer-S-PBM
==========================================
Integrates directly with TinyFormer's official `TASKS["detection"]` solver
(preserving official AMP, GradScaler, EMA, TensorBoard, PBM, and SSA training),
while managing deterministic seeding, checkpoint archival (`best_tinyformer_s_pbm.pth`
and `last_tinyformer_s_pbm.pth`), and dry-run verification.
"""

import shutil
import time
from pathlib import Path
from typing import Optional

from .model import build_official_runtime_config, load_official_yaml_config
from .utils import (
    PACKAGE_ROOT,
    ensure_official_repo_on_path,
    get_gpu_telemetry,
    load_yaml,
    resolve_path,
    set_seed,
    setup_logger,
)


def _safe_copy_checkpoint(src: Path, dst: Path) -> Optional[Path]:
    """Copies `src` to `dst` without overwriting an existing checkpoint (archives with timestamp if needed)."""
    if not src.is_file():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        ts = time.strftime("%Y%m%d_%H%M%S")
        archived = dst.with_name(f"{dst.stem}_{ts}{dst.suffix}")
        shutil.copy2(src, archived)
        return archived
    shutil.copy2(src, dst)
    return dst


def run_training(
    model_cfg_path: Path,
    dataset_cfg_path: Optional[Path] = None,
    resume_path: Optional[str] = None,
    tuning_path: Optional[str] = None,
    dry_run: bool = False,
) -> Path:
    """
    Runs (or dry-runs) TinyFormer-S-PBM training on the configured ultrasound dataset.
    Returns the path to the compiled official TinyFormer YAML config.
    """
    m_cfg = load_yaml(model_cfg_path)
    seed = int(m_cfg["training"].get("seed", 42))
    set_seed(seed)

    logs_dir = resolve_path(m_cfg["logging"]["logs_dir"], PACKAGE_ROOT)
    logger = setup_logger("TinyFormerTrainer", log_file=logs_dir / "train_launcher.log")

    telem = get_gpu_telemetry()
    logger.info("Hardware Telemetry: %s", telem)
    logger.info("Model Config: %s | Seed: %d", model_cfg_path, seed)

    compiled_yaml = build_official_runtime_config(
        model_cfg_path=model_cfg_path,
        dataset_cfg_path=dataset_cfg_path,
    )
    logger.info("Compiled official TinyFormer runtime YAML: %s", compiled_yaml)

    repo_dir = resolve_path(m_cfg["official_repo"]["repo_dir"], PACKAGE_ROOT)
    ensure_official_repo_on_path(repo_dir)

    if dry_run:
        # Validate that official YAMLConfig parses cleanly without starting training
        cfg = load_official_yaml_config(
            compiled_yaml,
            repo_dir=repo_dir,
            resume_path=resume_path,
            tuning_path=tuning_path,
        )
        logger.info("[DRY RUN] Official YAMLConfig validated. Model task=%s, epoches=%s", cfg.yaml_cfg.get("task"), cfg.yaml_cfg.get("epoches"))
        return compiled_yaml

    if not telem["cuda_available"]:
        logger.warning("CUDA is NOT available on this machine. Training on CPU will be extremely slow.")

    from engine.misc import dist_utils  # type: ignore
    from engine.solver import TASKS  # type: ignore

    dist_utils.setup_distributed(print_rank=0, print_method="builtin", seed=seed)
    cfg = load_official_yaml_config(
        compiled_yaml,
        repo_dir=repo_dir,
        resume_path=resume_path,
        tuning_path=tuning_path,
    )
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.fit()
    dist_utils.cleanup()

    # Archive best and latest checkpoints under models/TinyFormer_S_PBM/checkpoints/
    out_dir = resolve_path(m_cfg["logging"]["outputs_dir"], PACKAGE_ROOT)
    ckpt_dir = resolve_path(m_cfg["checkpoint"]["dir"], PACKAGE_ROOT)

    best_candidate = out_dir / "best_stg2.pth"
    if not best_candidate.is_file():
        best_candidate = out_dir / "best_stg1.pth"
    last_candidate = out_dir / "last.pth"

    saved_best = _safe_copy_checkpoint(best_candidate, ckpt_dir / "best_tinyformer_s_pbm.pth")
    saved_last = _safe_copy_checkpoint(last_candidate, ckpt_dir / "last_tinyformer_s_pbm.pth")
    logger.info("Archived checkpoints -> best: %s | last: %s", saved_best, saved_last)
    return compiled_yaml
