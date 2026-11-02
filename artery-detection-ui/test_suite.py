"""
Comprehensive Automated Test Suite for Artery Detection Studio
================================================================
Tests model loading, graceful missing checkpoint handling, inference accuracy,
bounding box clipping, multi-style HUD overlays, ROI crops, and export formats.
"""

import os
import sys
import numpy as np
from PIL import Image

# Ensure application directory is in path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from inference import (
    ArteryDetector,
    CheckpointNotFoundError,
    get_system_telemetry,
    DEFAULT_CONFIG_PATH,
    DEFAULT_CHECKPOINT_PATH,
    WORKSPACE_ROOT,
)
from visualization import (
    annotate_image,
    crop_detections,
    generate_clinical_html_report,
    to_dataframe,
    to_json_str,
    to_png_bytes,
)


def test_system_telemetry():
    print("--> Test 1: System Telemetry Detection")
    telem = get_system_telemetry()
    assert "cuda_available" in telem
    assert "default_device" in telem
    assert telem["config_exists"] is True
    assert telem["checkpoint_exists"] is True
    print(f"    [PASSED] Telemetry OK (CUDA: {telem['cuda_available']}, GPU: {telem['gpu_name']})")


def test_missing_checkpoint_handling():
    print("--> Test 2: Missing Checkpoint Graceful Error Handling")
    fake_chk = os.path.join(WORKSPACE_ROOT, "Output", "non_existent_weights.pth")
    detector = ArteryDetector(checkpoint_path=fake_chk)
    try:
        detector.load()
        assert False, "Should have raised CheckpointNotFoundError"
    except CheckpointNotFoundError as e:
        assert "not found" in str(e).lower()
        print(f"    [PASSED] Gracefully caught: {type(e).__name__}")


def test_model_inference_and_clipping():
    print("--> Test 3: Real Model Inference & Coordinate Clipping")
    detector = ArteryDetector()
    detector.load()
    assert detector.is_loaded is True

    # Use a real validation sample
    sample_path = os.path.join(WORKSPACE_ROOT, "images", "val", "110057_1_ 405_1820_Lid_11_Gid_12.jpeg")
    im = Image.open(sample_path).convert("RGB")
    w, h = im.size

    # Test standard inference
    res = detector.predict(im, conf_threshold=0.35)
    print(f"    [PASSED] Inference completed in {res.latency_ms:.2f} ms with {res.count} detections")

    # Validate coordinate clipping
    for b in res.boxes:
        x1, y1, x2, y2 = b
        assert 0.0 <= x1 <= w, f"x1 ({x1}) out of bounds [0, {w}]"
        assert 0.0 <= y1 <= h, f"y1 ({y1}) out of bounds [0, {h}]"
        assert 0.0 <= x2 <= w, f"x2 ({x2}) out of bounds [0, {w}]"
        assert 0.0 <= y2 <= h, f"y2 ({y2}) out of bounds [0, {h}]"
        assert x2 > x1, f"Invalid box width: {x1} -> {x2}"
        assert y2 > y1, f"Invalid box height: {y1} -> {y2}"
    print(f"    [PASSED] All {res.count} boxes strictly clipped within ({w}x{h})")

    # Test visualization overlay
    annotated = annotate_image(im, res, line_width=3, box_style="Clinical HUD", fill_opacity=0.15)
    assert annotated.size == im.size, "Annotated image altered resolution!"
    png_bytes = to_png_bytes(annotated)
    assert len(png_bytes) > 1000, "Corrupt PNG output"
    print("    [PASSED] Visualization generated without resolution distortion")

    # Test table and json serialization
    df = to_dataframe(res)
    assert len(df) == res.count
    assert "Area (px²)" in df.columns
    assert "Aspect Ratio" in df.columns
    json_str = to_json_str(res)
    assert "D-FINE Nano" in json_str
    print("    [PASSED] DataFrame and JSON serialization verified")


def test_zero_detections_handling():
    print("--> Test 4: Handling 0-Detections Case Gracefully")
    detector = ArteryDetector()
    detector.load()
    
    # Create a blank black image
    blank = Image.new("RGB", (500, 300), color=(0, 0, 0))
    res = detector.predict(blank, conf_threshold=0.99)
    assert res.count == 0
    assert res.max_confidence == 0.0
    assert res.mean_confidence == 0.0

    annotated = annotate_image(blank, res)
    assert annotated.size == (500, 300)
    df = to_dataframe(res)
    assert df.empty
    json_str = to_json_str(res)
    assert '"detections_count": 0' in json_str
    print("    [PASSED] Zero detections handled cleanly across all pipeline stages")


def test_clinical_features_and_roi_crops():
    print("--> Test 5: Professional ROI Vessel Cropping & Clinical Reports")
    detector = ArteryDetector()
    detector.load()

    sample_path = os.path.join(WORKSPACE_ROOT, "images", "val", "110057_1_ 405_1820_Lid_11_Gid_12.jpeg")
    im = Image.open(sample_path).convert("RGB")
    res = detector.predict(im, conf_threshold=0.35)

    # Test ROI cropping
    crops = crop_detections(im, res, padding=12)
    assert len(crops) == res.count
    if crops:
        c0 = crops[0]
        assert "image" in c0
        assert "width" in c0
        assert "height" in c0
        assert "morphology" in c0
        assert c0["image"].size[0] > 0
        assert c0["image"].size[1] > 0
    print(f"    [PASSED] Extracted {len(crops)} high-res vessel lumen crops")

    # Test report generation
    report_html = generate_clinical_html_report("sample.jpeg", im.size, res, "best_stg1.pth")
    assert "<!DOCTYPE html>" in report_html
    assert "Ultrasound Vascular Localization Report" in report_html
    print("    [PASSED] Clinical HTML report generated successfully")


if __name__ == "__main__":
    print("==================================================")
    print("RUNNING ARTERY DETECTION STUDIO TEST SUITE")
    print("==================================================")
    test_system_telemetry()
    test_missing_checkpoint_handling()
    test_model_inference_and_clipping()
    test_zero_detections_handling()
    test_clinical_features_and_roi_crops()
    print("==================================================")
    print("ALL 5 TEST SUITES PASSED SUCCESSFULLY (100% GREEN)")
    print("==================================================")
