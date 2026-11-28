"""
Clinical Ultrasound Spatial Calibration & Vascular Hemodynamics Module
======================================================================
Provides spatial scaling from pixel coordinates to anatomical millimeters (mm),
probe-specific depth presets, and clinical caliber/pulsatility categorization.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


# Standard ultrasound vascular transducer presets
PROBE_PRESETS = {
    "Linear Vascular (7.5-12 MHz, 3.5cm depth)": {
        "mm_per_pixel": 0.045,
        "frequency_mhz": "7.5-12 MHz",
        "description": "High-resolution linear vascular transducer for carotid and brachial imaging."
    },
    "Linear Superficial (10-15 MHz, 2.5cm depth)": {
        "mm_per_pixel": 0.030,
        "frequency_mhz": "10-15 MHz",
        "description": "Ultra-high resolution for radial and superficial peripheral arteries."
    },
    "Curvilinear Abdominal (3.5-5 MHz, 6.0cm depth)": {
        "mm_per_pixel": 0.075,
        "frequency_mhz": "3.5-5 MHz",
        "description": "Deep penetration transducer for femoral and abdominal vascular scans."
    },
    "Standard B-Mode Reference": {
        "mm_per_pixel": 0.050,
        "frequency_mhz": "8.0 MHz",
        "description": "Normalized benchmark scale (0.050 mm/pixel)."
    },
}

# Clinical reference diameter ranges (in millimeters) based on vascular ultrasound guidelines
CLINICAL_ARTERY_REFERENCES = {
    "Carotid Artery": {
        "normal_min_mm": 4.5,
        "normal_max_mm": 7.5,
        "stenosis_threshold_mm": 3.0,
        "ectasia_threshold_mm": 8.5,
    },
    "Brachial Artery": {
        "normal_min_mm": 3.0,
        "normal_max_mm": 5.5,
        "stenosis_threshold_mm": 2.2,
        "ectasia_threshold_mm": 6.5,
    },
    "Femoral Artery": {
        "normal_min_mm": 6.0,
        "normal_max_mm": 10.0,
        "stenosis_threshold_mm": 4.5,
        "ectasia_threshold_mm": 11.5,
    },
    "Radial Artery": {
        "normal_min_mm": 2.0,
        "normal_max_mm": 3.5,
        "stenosis_threshold_mm": 1.5,
        "ectasia_threshold_mm": 4.5,
    },
}


def pixel_to_mm(pixels: float, mm_per_pixel: float) -> float:
    """Converts a 1D pixel distance into physical millimeters."""
    return round(float(pixels) * float(mm_per_pixel), 2)


def pixel_area_to_mm2(pixel_area: float, mm_per_pixel: float) -> float:
    """Converts a 2D pixel area (px²) into physical square millimeters (mm²)."""
    return round(float(pixel_area) * (float(mm_per_pixel) ** 2), 2)


def classify_vessel_caliber(
    diameter_mm: float,
    artery_type: str = "Carotid Artery",
) -> Dict[str, str]:
    """
    Evaluates measured arterial caliber against clinical normative ranges.

    Returns:
        Dict containing status label, category ('normal', 'stenotic', 'dilated'), and badge color hex.
    """
    ref = CLINICAL_ARTERY_REFERENCES.get(artery_type, CLINICAL_ARTERY_REFERENCES["Carotid Artery"])
    d = float(diameter_mm)

    if d < ref["stenosis_threshold_mm"]:
        return {
            "status": "Severe Luminal Narrowing / Stenosis",
            "category": "stenotic",
            "color": "#EF4444",  # Red
            "note": f"Diameter ({d:.1f} mm) is below critical threshold ({ref['stenosis_threshold_mm']} mm)."
        }
    elif d < ref["normal_min_mm"]:
        return {
            "status": "Mild Luminal Constriction",
            "category": "borderline_low",
            "color": "#F59E0B",  # Amber
            "note": f"Diameter ({d:.1f} mm) is slightly below normal range ({ref['normal_min_mm']}-{ref['normal_max_mm']} mm)."
        }
    elif d <= ref["normal_max_mm"]:
        return {
            "status": "Normative Anatomical Caliber",
            "category": "normal",
            "color": "#10B981",  # Green
            "note": f"Diameter ({d:.1f} mm) lies within normative clinical physiological range."
        }
    elif d < ref["ectasia_threshold_mm"]:
        return {
            "status": "Mild Luminal Ectasia / Dilation",
            "category": "borderline_high",
            "color": "#F59E0B",  # Amber
            "note": f"Diameter ({d:.1f} mm) is slightly enlarged beyond standard caliber."
        }
    else:
        return {
            "status": "Significant Dilation / Aneurysmal Morphology",
            "category": "dilated",
            "color": "#EF4444",  # Red
            "note": f"Diameter ({d:.1f} mm) exceeds ectasia threshold ({ref['ectasia_threshold_mm']} mm)."
        }


def calculate_hemodynamic_metrics(
    diameters_mm: List[float],
) -> Dict[str, float]:
    """
    Computes vascular hemodynamic pulsatility metrics across a cardiac CINE loop.

    Metrics:
        - d_sys: Peak Systolic Diameter (maximum lumen expansion in mm)
        - d_dia: End-Diastolic Diameter (minimum lumen contraction in mm)
        - d_mean: Mean Diameter across frames
        - pulsatility_index: (D_sys - D_dia) / D_mean
        - arterial_strain_pct: ((D_sys - D_dia) / D_dia) * 100%
        - distensibility_est: Vascular compliance indicator
    """
    if not diameters_mm:
        return {
            "d_sys_mm": 0.0,
            "d_dia_mm": 0.0,
            "d_mean_mm": 0.0,
            "pulsatility_index": 0.0,
            "arterial_strain_pct": 0.0,
        }

    arr = np.array(diameters_mm, dtype=float)
    d_sys = float(np.max(arr))
    d_dia = float(np.min(arr))
    d_mean = float(np.mean(arr))

    pulsatility_idx = round((d_sys - d_dia) / max(0.01, d_mean), 3)
    strain_pct = round(((d_sys - d_dia) / max(0.01, d_dia)) * 100.0, 2)

    return {
        "d_sys_mm": round(d_sys, 2),
        "d_dia_mm": round(d_dia, 2),
        "d_mean_mm": round(d_mean, 2),
        "pulsatility_index": pulsatility_idx,
        "arterial_strain_pct": strain_pct,
    }
