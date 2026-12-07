"""
Comprehensive Automated Test Suite for Artery Detection Studio
================================================================
Tests model loading, graceful missing checkpoint handling, inference accuracy,
bounding box clipping, multi-style HUD overlays, ROI crops, transducer spatial
calibration, and dynamic CINE-loop pulsatility waveform tracking.
"""

import os
import sys
import numpy as np
import pandas as pd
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
from calibration import (
    pixel_to_mm,
    pixel_area_to_mm2,
    classify_vessel_caliber,
    calculate_hemodynamic_metrics,
    PROBE_PRESETS,
    CLINICAL_ARTERY_REFERENCES,
)
from batch_video_inference import (
    UltrasoundCINETracker,
    frames_to_animated_gif,
    compute_iou,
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

    sample_path = os.path.join(WORKSPACE_ROOT, "images", "val", "110057_1_ 405_1820_Lid_11_Gid_12.jpeg")
    im = Image.open(sample_path).convert("RGB")
    w, h = im.size

    res = detector.predict(im, conf_threshold=0.35)
    print(f"    [PASSED] Inference completed in {res.latency_ms:.2f} ms with {res.count} detections")

    for b in res.boxes:
        x1, y1, x2, y2 = b
        assert 0.0 <= x1 <= w, f"x1 ({x1}) out of bounds [0, {w}]"
        assert 0.0 <= y1 <= h, f"y1 ({y1}) out of bounds [0, {h}]"
        assert 0.0 <= x2 <= w, f"x2 ({x2}) out of bounds [0, {w}]"
        assert 0.0 <= y2 <= h, f"y2 ({y2}) out of bounds [0, {h}]"
        assert x2 > x1, f"Invalid box width: {x1} -> {x2}"
        assert y2 > y1, f"Invalid box height: {y1} -> {y2}"
    print(f"    [PASSED] All {res.count} boxes strictly clipped within ({w}x{h})")

    annotated = annotate_image(im, res, line_width=3, box_style="Clinical HUD", fill_opacity=0.15, mm_per_pixel=0.05)
    assert annotated.size == im.size, "Annotated image altered resolution!"
    png_bytes = to_png_bytes(annotated)
    assert len(png_bytes) > 1000, "Corrupt PNG output"
    print("    [PASSED] Visualization generated without resolution distortion")

    df = to_dataframe(res, mm_per_pixel=0.05)
    assert len(df) == res.count
    assert "Area (px²)" in df.columns
    assert "Width (mm)" in df.columns
    assert "Lumen Area (mm²)" in df.columns
    json_str = to_json_str(res, mm_per_pixel=0.05)
    assert "D-FINE Nano" in json_str
    assert "calibrated_mm" in json_str
    print("    [PASSED] Calibrated DataFrame and JSON serialization verified")


def test_zero_detections_handling():
    print("--> Test 4: Handling 0-Detections Case Gracefully")
    detector = ArteryDetector()
    detector.load()

    blank = Image.new("RGB", (500, 300), color=(0, 0, 0))
    res = detector.predict(blank, conf_threshold=0.99)
    assert res.count == 0
    assert res.max_confidence == 0.0
    assert res.mean_confidence == 0.0

    annotated = annotate_image(blank, res)
    assert annotated.size == (500, 300)
    df = to_dataframe(res, mm_per_pixel=0.05)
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

    crops = crop_detections(im, res, padding=12, mm_per_pixel=0.045)
    assert len(crops) == res.count
    if crops:
        c0 = crops[0]
        assert "image" in c0
        assert "diameter_mm" in c0
        assert "area_mm2" in c0
        assert c0["diameter_mm"] > 0
    print(f"    [PASSED] Extracted {len(crops)} high-res vessel lumen crops with physical mm metrics")

    report_html = generate_clinical_html_report("sample.jpeg", im.size, res, "best_stg1.pth", mm_per_pixel=0.045)
    assert "<!DOCTYPE html>" in report_html
    assert "Spatial Calibration" in report_html
    print("    [PASSED] Calibrated clinical HTML report generated successfully")


def test_spatial_calibration_and_caliber():
    print("--> Test 6: Transducer Spatial Calibration & Caliber Classification")
    scale = 0.045  # 0.045 mm/px
    # 100 pixels = 4.5 mm
    mm_val = pixel_to_mm(100.0, scale)
    assert mm_val == 4.5

    # 100 x 100 px = 10,000 px² = 20.25 mm²
    area_mm2 = pixel_area_to_mm2(10000.0, scale)
    assert area_mm2 == 20.25

    # Test clinical classification
    carotid_norm = classify_vessel_caliber(5.8, "Carotid Artery")
    assert carotid_norm["category"] == "normal"

    carotid_stenotic = classify_vessel_caliber(2.1, "Carotid Artery")
    assert carotid_stenotic["category"] == "stenotic"

    carotid_dilated = classify_vessel_caliber(9.5, "Carotid Artery")
    assert carotid_dilated["category"] == "dilated"

    print("    [PASSED] Caliber classification accurately identifies normal, stenotic, and dilated vessels")


def test_cine_loop_tracking_and_hemodynamics():
    print("--> Test 7: Ultrasound CINE-Loop Dynamic Tracking & Hemodynamics")
    detector = ArteryDetector()
    detector.load()

    # Create synthetic frame sequence using real validation frame
    sample_path = os.path.join(WORKSPACE_ROOT, "images", "val", "110057_1_ 405_1820_Lid_11_Gid_12.jpeg")
    im = Image.open(sample_path).convert("RGB")
    frames = [im.copy() for _ in range(5)]

    tracker = UltrasoundCINETracker(detector, mm_per_pixel=0.05, fps=15.0)
    cine_res = tracker.process_frames(frames, conf_threshold=0.35)

    assert cine_res["total_frames"] == 5
    assert cine_res["detected_frames"] > 0
    assert "temporal_df" in cine_res
    assert "hemodynamics" in cine_res

    hemo = cine_res["hemodynamics"]
    assert "d_sys_mm" in hemo
    assert "d_dia_mm" in hemo
    assert "pulsatility_index" in hemo
    assert "arterial_strain_pct" in hemo

    # Test GIF generation
    gif_bytes = frames_to_animated_gif(cine_res["annotated_frames"], duration_ms=100)
    assert len(gif_bytes) > 500

    print(f"    [PASSED] Tracked {cine_res['detected_frames']}/{cine_res['total_frames']} frames, computed hemodynamic indices (PI: {hemo['pulsatility_index']})")


if __name__ == "__main__":
    print("==================================================")
    print("RUNNING ARTERY DETECTION STUDIO EXTENDED TEST SUITE")
    print("==================================================")
    test_system_telemetry()
    test_missing_checkpoint_handling()
    test_model_inference_and_clipping()
    test_zero_detections_handling()
    test_clinical_features_and_roi_crops()  
    test_spatial_calibration_and_caliber()
    test_cine_loop_tracking_and_hemodynamics()
    print("==================================================")
    print("ALL 7 TEST SUITES PASSED SUCCESSFULLY (100% GREEN)")
    print("==================================================")
