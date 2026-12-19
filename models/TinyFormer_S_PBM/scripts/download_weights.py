"""
Pretrained Weights Setup & Verification Script
==============================================
Checks for official TinyFormer-S-PBM weights under `models/TinyFormer_S_PBM/weights/`
and optionally downloads them when `--download` is explicitly passed.
"""

import argparse
import sys
import urllib.request
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


OFFICIAL_WEIGHTS = {
    "tinyformer_dinov3_s_coco_pbm.pth": {
        "description": "Official TinyFormer-S-PBM COCO pretrained checkpoint (51.5 AP)",
        "url": "http://140.113.110.150:5000/sharing/AhP1PzOpi",
        "gdrive_folder": "https://drive.google.com/drive/folders/1yIsUO14g5EyTFRbDeISoNJSDqNeSgT5o",
    },
    "vitt_distill.pt": {
        "description": "DINOv3 ViT-Tiny distilled backbone weights (required for training from scratch)",
        "url": None,
        "gdrive_folder": "https://drive.google.com/drive/folders/1yIsUO14g5EyTFRbDeISoNJSDqNeSgT5o",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check or download official TinyFormer-S-PBM pretrained weights")
    parser.add_argument("--download", action="store_true", help="Attempt direct download where HTTP URL is available")
    args = parser.parse_args()

    weights_dir = PACKAGE_ROOT / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("TINYFORMER-S-PBM PRETRAINED WEIGHTS STATUS")
    print("=" * 72)
    for fname, meta in OFFICIAL_WEIGHTS.items():
        fpath = weights_dir / fname
        if fpath.is_file():
            size_mb = fpath.stat().st_size / (1024 ** 2)
            print(f"[FOUND]   {fname} ({size_mb:.1f} MB) - {meta['description']}")
        else:
            print(f"[MISSING] {fname} - {meta['description']}")
            print(f"          Official Google Drive folder: {meta['gdrive_folder']}")
            if meta["url"]:
                print(f"          Direct mirror link         : {meta['url']}")
            if args.download and meta["url"]:
                print(f"          Downloading {fname} -> {fpath} ...")
                try:
                    urllib.request.urlretrieve(meta["url"], str(fpath))
                    print(f"          [OK] Downloaded {fname}")
                except Exception as exc:
                    print(f"          [FAILED] Download error: {exc} (download manually from Google Drive)")
    print("=" * 72)


if __name__ == "__main__":
    main()
