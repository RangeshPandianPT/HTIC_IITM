"""
Loss Function Wrapper for TinyFormer-S-PBM
==========================================
Exposes the official `DEIMCriterion` and `HungarianMatcher` configured
inside `TinyFormer/engine/deim/deim_criterion.py`.
"""

from typing import Any
from .utils import ensure_official_repo_on_path


def get_official_criterion(yaml_cfg: Any):
    """Returns the official `DEIMCriterion` instance from a loaded `YAMLConfig`."""
    ensure_official_repo_on_path()
    return yaml_cfg.criterion
