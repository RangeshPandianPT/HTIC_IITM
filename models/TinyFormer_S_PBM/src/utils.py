"""
Shared utilities for TinyFormer-S-PBM training, evaluation, and inference.
Handles relative path resolution, YAML config loading, deterministic seeding,
logging, and hardware telemetry.
"""

import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

# Package root: models/TinyFormer_S_PBM/
PACKAGE_ROOT = Path(__file__).resolve().parent.parent

# Keep Keras/Matplotlib caches inside writable workspace logs
os.environ.setdefault("KERAS_HOME", str(PACKAGE_ROOT / "logs" / ".keras"))
os.environ.setdefault("MPLCONFIGDIR", str(PACKAGE_ROOT / "logs" / ".mpl"))


def resolve_path(path_str: str, base_dir: Optional[Path] = None) -> Path:
    """Resolves a relative or absolute path against `base_dir` (defaults to PACKAGE_ROOT)."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    root = base_dir if base_dir is not None else PACKAGE_ROOT
    return (root / p).resolve()


def load_yaml(path: Path) -> Dict[str, Any]:
    """Loads a YAML file safely and returns a dictionary."""
    if not path.is_file():
        raise FileNotFoundError(f"YAML configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML dictionary in {path}, got {type(data).__name__}")
    return data


def save_yaml(data: Dict[str, Any], path: Path) -> None:
    """Writes a dictionary to a YAML file, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False)


def set_seed(seed: int = 42) -> None:
    """Sets deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def setup_logger(name: str = "TinyFormer_S_PBM", log_file: Optional[Path] = None, level: int = logging.INFO) -> logging.Logger:
    """Configures console and optional file logging."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def ensure_official_repo_on_path(repo_dir: Optional[Path] = None) -> Path:
    """Adds the official TinyFormer repository to `sys.path` if present."""
    target = repo_dir if repo_dir is not None else (PACKAGE_ROOT / "TinyFormer")
    if not target.is_dir():
        raise FileNotFoundError(
            f"Official TinyFormer repository not found at {target}. "
            "Clone https://github.com/mmpmmpmmpjosh/TinyFormer.git into models/TinyFormer_S_PBM/TinyFormer."
        )
    target_str = str(target)
    if target_str not in sys.path:
        sys.path.insert(0, target_str)
    return target


def get_gpu_telemetry() -> Dict[str, Any]:
    """Returns PyTorch and CUDA hardware telemetry."""
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_count": 0,
        "gpu_name": "CPU",
        "total_vram_gb": 0.0,
        "free_vram_gb": 0.0,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if info["cuda_available"]:
            info["gpu_count"] = torch.cuda.device_count()
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["total_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
            free_bytes, _ = torch.cuda.mem_get_info(0)
            info["free_vram_gb"] = round(free_bytes / (1024 ** 3), 2)
    except Exception:
        pass
    return info
