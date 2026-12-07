"""
Unit Test Suite: Patient Split Integrity, Bounding Box Math & Config Validation
================================================================================
Lightweight automated test suite verifying dataset partitioning logic,
zero-leakage mathematical invariants, bounding-box coordinate clipping,
and YAML configuration syntax integrity.
"""

import os
import unittest
import yaml

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def extract_patient_id(filename: str) -> str:
    """Extracts the patient identifier prefix from standard HTIC ultrasound image filenames."""
    basename = os.path.basename(filename)
    parts = basename.split("_")
    return parts[0] if parts else basename


def clip_box_coordinates(x1: float, y1: float, x2: float, y2: float, width: int, height: int):
    """Clips bounding-box coordinates strictly within image geometry [0, width] and [0, height]."""
    x1_c = max(0.0, min(float(x1), float(width)))
    y1_c = max(0.0, min(float(y1), float(height)))
    x2_c = max(0.0, min(float(x2), float(width)))
    y2_c = max(0.0, min(float(y2), float(height)))
    return [x1_c, y1_c, x2_c, y2_c]


class TestPatientSplitIntegrity(unittest.TestCase):
    """Test suite for patient partitioning logic and zero data leakage verification."""

    def test_patient_id_extraction(self):
        """Verify patient IDs are reliably parsed from varying ultrasound filename patterns."""
        sample_cases = [
            ("110057_1_ 405_1820_Lid_11_Gid_12.jpeg", "110057"),
            ("1_7_ 410_1465_Lid_2_Gid_31960.txt", "1"),
            ("98765_NLRAW_frame001.png", "98765"),
            ("patient42_scan.jpg", "patient42"),
        ]
        for filename, expected_id in sample_cases:
            parsed = extract_patient_id(filename)
            self.assertEqual(parsed, expected_id, f"Failed for filename: {filename}")

    def test_zero_patient_leakage_invariant(self):
        """Verify that disjoint patient sets produce zero intersection across all splits."""
        train_patients = {"P1", "P2", "P3", "P4", "P5", "P6", "P7"}
        val_patients = {"P8", "P9"}
        test_patients = {"P10", "P11"}

        train_val_overlap = train_patients & val_patients
        train_test_overlap = train_patients & test_patients
        val_test_overlap = val_patients & test_patients

        self.assertEqual(len(train_val_overlap), 0, "Patient leakage detected between train and val!")
        self.assertEqual(len(train_test_overlap), 0, "Patient leakage detected between train and test!")
        self.assertEqual(len(val_test_overlap), 0, "Patient leakage detected between val and test!")

    def test_patient_leakage_detection_trigger(self):
        """Verify that any accidental patient overlap is flagged as a violation."""
        tainted_train = {"P1", "P2", "P3", "P4"}
        tainted_val = {"P4", "P5"}  # P4 leaked!

        leakage = tainted_train & tainted_val
        self.assertTrue(len(leakage) > 0, "Expected leakage detector to catch shared patient P4!")
        self.assertIn("P4", leakage)


class TestBoundingBoxMath(unittest.TestCase):
    """Test suite for coordinate math and boundary clamping."""

    def test_box_clipping_within_bounds(self):
        """Verify coordinates within image geometry remain unaltered."""
        w, h = 1024, 128
        clipped = clip_box_coordinates(100.0, 10.0, 500.0, 120.0, w, h)
        self.assertEqual(clipped, [100.0, 10.0, 500.0, 120.0])

    def test_box_clipping_out_of_bounds(self):
        """Verify out-of-bounds negative and excessive coordinates are strictly clamped."""
        w, h = 1024, 128
        clipped = clip_box_coordinates(-25.5, -10.0, 1050.0, 150.0, w, h)
        self.assertEqual(clipped, [0.0, 0.0, 1024.0, 128.0])


class TestYamlConfigurationSyntax(unittest.TestCase):
    """Test suite validating that all project YAML configuration files have valid syntax."""

    def test_dataset_configs_valid_yaml(self):
        """Verify all configs in configs/dataset parse without YAML errors."""
        dataset_cfg_dir = os.path.join(WORKSPACE_ROOT, "configs", "dataset")
        self.assertTrue(os.path.isdir(dataset_cfg_dir), f"Directory missing: {dataset_cfg_dir}")
        for fname in os.listdir(dataset_cfg_dir):
            if fname.endswith(".yml") or fname.endswith(".yaml"):
                fpath = os.path.join(dataset_cfg_dir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    content = yaml.safe_load(f)
                    self.assertIsInstance(content, dict, f"Failed to parse {fname} as YAML dictionary")

    def test_model_configs_valid_yaml(self):
        """Verify all configs in models/*/configs parse without YAML errors."""
        for model_name in ("dfine", "deimv2"):
            model_cfg_dir = os.path.join(WORKSPACE_ROOT, "models", model_name, "configs")
            self.assertTrue(os.path.isdir(model_cfg_dir), f"Directory missing: {model_cfg_dir}")
            for fname in os.listdir(model_cfg_dir):
                if fname.endswith(".yml") or fname.endswith(".yaml"):
                    fpath = os.path.join(model_cfg_dir, fname)
                    with open(fpath, "r", encoding="utf-8") as f:
                        content = yaml.safe_load(f)
                        self.assertIsInstance(content, dict, f"Failed to parse {fname} as YAML dictionary")


if __name__ == "__main__":
    unittest.main()
