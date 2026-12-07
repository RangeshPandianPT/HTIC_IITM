# D-FINE Nano — Artery Detection Workspace

Dedicated workspace for the **D-FINE Nano (`HGNetv2-B0`)** ultrasound artery localization model.

## Folder Contents

- `configs/`: Model training YAML configurations (`dfine_hgnetv2_n_patient_split.yml`, etc.)
- `scripts/training/`: Training automation, notebook builders, and console monitors
- `scripts/evaluation/`: Smoke tests and inference visualization scripts
- `scripts/reports/`: PDF report generation scripts
- `notebooks/`: RTX 4090 and Colab/Kaggle training notebooks
- `reports/`: Completed 10-epoch training logs, JSON telemetry, CSV/MD tables, and PDF report

> **Shared Dependencies:**  
> The core `D-FINE/` submodule, shared `images/` & `annotations/` patient-split dataset, `Output/` checkpoints, and `artery-detection-ui/` remain at the repository root so all relative inference and training paths stay intact.

## Quick Commands (Run from Repository Root)

```bash
# Train / Resume D-FINE Nano (Patient-Independent Split)
python D-FINE/train.py -c D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml --use-amp

# Evaluate Best Stage-1 Checkpoint
python D-FINE/train.py -c D-FINE/configs/dfine/custom/dfine_hgnetv2_n_patient_split.yml -r Output/dfine_hgnetv2_n_patient_split/best_stg1.pth --test-only

# Run Smoke Test
python models/dfine/scripts/evaluation/smoke_test_patient_split.py
```
