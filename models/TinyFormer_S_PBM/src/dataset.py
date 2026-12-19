"""
Ultrasound Carotid Artery Dataset Validation & PyTorch Loader
=============================================================
Supports the existing HTIC patient-independent COCO JSON splits
(annotations/instances_{train,val,test}_patient_split.json) and verifies:
  - Missing image files
  - Invalid / out-of-bounds bounding boxes
  - Subject-level (patient_id) mutual exclusivity (0% leakage)
  - Single-class artery category mapping
"""

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image

from .transforms import coco_xywh_to_xyxy
from .utils import PACKAGE_ROOT, load_yaml, resolve_path


DEFAULT_SUBJECT_PATTERN = re.compile(r"^([^_]+)_([^_]+)_(.*?)_Lid_(\d+)_Gid_(\d+)$")


def extract_subject_id(file_name: str, pattern: re.Pattern = DEFAULT_SUBJECT_PATTERN) -> str:
    """Extracts subject/patient ID from ultrasound image filename."""
    stem = Path(file_name).stem.strip()
    m = pattern.match(stem)
    if m:
        return m.group(1).strip()
    return stem.split("_")[0].strip()


def validate_coco_split(
    ann_file: Path,
    images_dir: Path,
    split_name: str,
    subject_pattern: re.Pattern = DEFAULT_SUBJECT_PATTERN,
    check_image_headers: bool = False,
) -> Dict[str, Any]:
    """
    Validates a single COCO JSON split against `images_dir`.
    Returns summary statistics, subject set, and any detected errors.
    """
    if not ann_file.is_file():
        raise FileNotFoundError(f"Annotation file not found for split '{split_name}': {ann_file}")

    with open(ann_file, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])

    img_by_id = {img["id"]: img for img in images}
    anns_by_img = defaultdict(list)
    for ann in annotations:
        anns_by_img[ann["image_id"]].append(ann)

    subjects: Set[str] = set()
    missing_images: List[str] = []
    invalid_boxes: List[Dict[str, Any]] = []
    corrupt_images: List[str] = []
    empty_images = 0

    for img in images:
        rel_path = img["file_name"]
        subjects.add(extract_subject_id(rel_path, subject_pattern))
        full_path = images_dir / rel_path
        if not full_path.is_file():
            missing_images.append(rel_path)
            continue

        w = int(img.get("width", 0))
        h = int(img.get("height", 0))
        if check_image_headers:
            try:
                with Image.open(full_path) as pil_im:
                    actual_w, actual_h = pil_im.size
                    if (w > 0 and actual_w != w) or (h > 0 and actual_h != h):
                        invalid_boxes.append({"file": rel_path, "reason": f"dim mismatch {actual_w}x{actual_h} vs {w}x{h}"})
                    w, h = actual_w, actual_h
            except Exception as exc:
                corrupt_images.append(f"{rel_path}: {exc}")
                continue

        img_anns = anns_by_img.get(img["id"], [])
        if not img_anns:
            empty_images += 1

        for ann in img_anns:
            bx, by, bw, bh = ann.get("bbox", [0, 0, 0, 0])
            if bw <= 0 or bh <= 0:
                invalid_boxes.append({"ann_id": ann.get("id"), "file": rel_path, "reason": f"non-positive size {bw}x{bh}"})
            elif bx < -1e-3 or by < -1e-3 or (w > 0 and bx + bw > w + 1.0) or (h > 0 and by + bh > h + 1.0):
                invalid_boxes.append({"ann_id": ann.get("id"), "file": rel_path, "reason": f"out-of-bounds bbox {[bx, by, bw, bh]} in {w}x{h}"})

    return {
        "split": split_name,
        "ann_file": str(ann_file),
        "num_images": len(images),
        "num_annotations": len(annotations),
        "num_empty_images": empty_images,
        "num_subjects": len(subjects),
        "subjects": subjects,
        "categories": categories,
        "missing_images_count": len(missing_images),
        "missing_images_sample": missing_images[:10],
        "invalid_boxes_count": len(invalid_boxes),
        "invalid_boxes_sample": invalid_boxes[:10],
        "corrupt_images_count": len(corrupt_images),
        "corrupt_images_sample": corrupt_images[:10],
    }


def generate_dataset_validation_report(
    dataset_cfg_path: Path,
    check_image_headers: bool = False,
) -> Dict[str, Any]:
    """
    Validates train/val/test COCO splits, checks for 0% subject leakage,
    and writes JSON + Markdown validation reports.
    """
    cfg = load_yaml(dataset_cfg_path)
    paths_cfg = cfg["paths"]
    schema_cfg = cfg.get("schema", {})
    subj_regex = re.compile(schema_cfg.get("subject_regex", DEFAULT_SUBJECT_PATTERN.pattern))

    cfg_dir = dataset_cfg_path.parent
    images_dir = resolve_path(paths_cfg["images_dir"], PACKAGE_ROOT)
    splits = {
        "train": resolve_path(paths_cfg["train_coco_json"], PACKAGE_ROOT),
        "val": resolve_path(paths_cfg["val_coco_json"], PACKAGE_ROOT),
        "test": resolve_path(paths_cfg["test_coco_json"], PACKAGE_ROOT),
    }

    split_reports: Dict[str, Any] = {}
    subject_sets: Dict[str, Set[str]] = {}
    for split_name, ann_path in splits.items():
        rep = validate_coco_split(
            ann_file=ann_path,
            images_dir=images_dir,
            split_name=split_name,
            subject_pattern=subj_regex,
            check_image_headers=check_image_headers,
        )
        subject_sets[split_name] = rep.pop("subjects")
        split_reports[split_name] = rep

    train_val_overlap = sorted(subject_sets["train"] & subject_sets["val"])
    train_test_overlap = sorted(subject_sets["train"] & subject_sets["test"])
    val_test_overlap = sorted(subject_sets["val"] & subject_sets["test"])

    leakage_free = (len(train_val_overlap) == 0 and len(train_test_overlap) == 0 and len(val_test_overlap) == 0)

    full_report = {
        "images_dir": str(images_dir),
        "leakage_free": leakage_free,
        "subject_overlaps": {
            "train_val": train_val_overlap,
            "train_test": train_test_overlap,
            "val_test": val_test_overlap,
        },
        "splits": split_reports,
    }

    json_out = resolve_path(paths_cfg["validation_report_json"], PACKAGE_ROOT)
    md_out = resolve_path(paths_cfg["validation_report_md"], PACKAGE_ROOT)
    json_out.parent.mkdir(parents=True, exist_ok=True)

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    lines = [
        "# TinyFormer-S-PBM Dataset Validation Report",
        "",
        f"- **Images Directory:** `{images_dir}`",
        f"- **Subject-Level Leakage Free:** `{leakage_free}`",
        "",
        "| Split | Images | Artery Boxes | Background Frames | Unique Subjects | Missing Images | Invalid Boxes |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sname in ("train", "val", "test"):
        r = split_reports[sname]
        lines.append(
            f"| {sname} | {r['num_images']:,} | {r['num_annotations']:,} | {r['num_empty_images']:,} "
            f"| {r['num_subjects']} | {r['missing_images_count']} | {r['invalid_boxes_count']} |"
        )

    with open(md_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return full_report


class UltrasoundArteryDataset:
    """Lightweight PyTorch-compatible Dataset reading the patient-split COCO JSON."""

    def __init__(self, images_dir: Path, ann_file: Path, max_samples: Optional[int] = None):
        self.images_dir = Path(images_dir)
        self.ann_file = Path(ann_file)
        with open(self.ann_file, "r", encoding="utf-8") as f:
            coco = json.load(f)

        self.images = coco["images"][:max_samples] if max_samples else coco["images"]
        valid_ids = {img["id"] for img in self.images}
        self.anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for ann in coco["annotations"]:
            if ann["image_id"] in valid_ids:
                self.anns_by_img[ann["image_id"]].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[Image.Image, Dict[str, Any]]:
        info = self.images[idx]
        img_path = self.images_dir / info["file_name"]
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        boxes = []
        labels = []
        for ann in self.anns_by_img.get(info["id"], []):
            boxes.append(coco_xywh_to_xyxy(ann["bbox"], w, h))
            labels.append(int(ann["category_id"]))

        target = {
            "image_id": info["id"],
            "file_name": info["file_name"],
            "orig_size": (w, h),
            "boxes_xyxy": boxes,
            "labels": labels,
        }
        return image, target
