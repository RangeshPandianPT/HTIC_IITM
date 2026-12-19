"""
Environment & RTX 4090 CUDA Diagnostic Script
=============================================
Displays Python, PyTorch, CUDA runtime, GPU name, total/free VRAM,
installed dependencies, and official TinyFormer import status.
"""

import importlib
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from src.utils import ensure_official_repo_on_path, get_gpu_telemetry


REQUIRED_PACKAGES = [
    "torch",
    "torchvision",
    "faster_coco_eval",
    "yaml",
    "tensorboard",
    "scipy",
    "calflops",
    "transformers",
    "timm",
    "cv2",
    "PIL",
    "numpy",
    "pandas",
    "matplotlib",
    "onnx",
    "onnxruntime",
]


def main() -> None:
    telem = get_gpu_telemetry()
    print("=" * 68)
    print("TINYFORMER-S-PBM WORKSTATION ENVIRONMENT CHECK")
    print("=" * 68)
    print(f"Python Version    : {telem['python_version']}")
    print(f"PyTorch Version   : {telem['torch_version']}")
    print(f"CUDA Available    : {telem['cuda_available']}")
    print(f"CUDA Runtime      : {telem['cuda_version']}")
    print(f"GPU Device        : {telem['gpu_name']} (Count: {telem['gpu_count']})")
    print(f"Total GPU Memory  : {telem['total_vram_gb']} GB")
    print(f"Free GPU Memory   : {telem['free_vram_gb']} GB")

    print("\n--- Dependency Status ---")
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK]      {pkg:<18} ({ver})")
        except ImportError:
            print(f"  [MISSING] {pkg}")

    print("\n--- Official TinyFormer Repository Status ---")
    try:
        repo_dir = ensure_official_repo_on_path()
        import engine.core  # type: ignore  # noqa: F401
        import engine.solver  # type: ignore  # noqa: F401
        print(f"  [OK] TinyFormer core imported from: {repo_dir}")
    except Exception as exc:
        print(f"  [ERROR] TinyFormer import failed: {exc}")
    print("=" * 68)


if __name__ == "__main__":
    main()
