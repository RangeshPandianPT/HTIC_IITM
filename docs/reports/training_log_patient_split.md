# D-FINE Patient-Independent Training Log (10 Epochs)

- **Dataset:** HTIC Single-Class Artery Detection (Patient-Independent Split)
- **Train:** 190 Patients (65,398 images, 37,568 artery boxes, 27,830 background strips)
- **Validation:** 24 Patients (9,097 images, 5,650 artery boxes, 3,447 background strips)
- **Test:** 24 Patients (8,090 images, 3,929 artery boxes, 4,161 background strips) — *Strictly held out*
- **Model:** D-FINE Nano (`HGNetv2-B0`, 3.72M params, 7.12 GFLOPs)
- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)
- **Output Directory:** `D:\HTIC\Output\dfine_hgnetv2_n_patient_split`

---

## Epoch History

| Epoch | Train Loss | VFL Loss | BBox Loss | GIoU Loss | Val mAP@50:95 | Val mAP@50 | Val mAP@75 | Precision | Recall | F1-Score | FP on Empty Strips | Best Checkpoint | Timestamp |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| *Baseline (Epoch 0 on Leaked)* | *N/A* | *N/A* | *N/A* | *N/A* | *73.5%* | *88.1%* | *81.9%* | *74.98%* | *99.27%* | *85.43%* | *1,872 / 3,447* | `last.pth` | *2026-10-14 12:20* |

| 0 | 12.3538 | 0.6165 | 0.1045 | 0.1858 | 71.18% | 86.99% | 80.94% | 81.62% | 94.00% | 87.37% | ~1,260 / 3,447 | `best_stg1.pth` | 2026-10-14 14:51:27 |

| 1 (Epoch 2) | 11.6986 | 0.5898 | 0.0965 | 0.1738 | 70.52% | 86.86% | 80.04% | 76.08% | 98.30% | 85.78% | 1,746 / 3,447 | `best_stg1_epoch1.pth` | 2026-10-16 22:39:12 |
| 2 (Epoch 3) | 11.4713 | 0.5900 | 0.0937 | 0.1712 | 70.38% | 86.77% | 81.10% | 75.80% | 98.02% | 85.49% | 1,768 / 3,447 | `best_stg1_epoch2.pth` | 2026-10-17 15:08:55 |
| 3 (Epoch 4) | 11.0563 | 0.5722 | 0.0870 | 0.1609 | 70.97% | 87.00% | 81.74% | 75.68% | 98.07% | 85.43% | 1,781 / 3,447 | `best_stg1_epoch3.pth` | 2026-10-21 14:31:30 |
| 4 (Epoch 5) | 10.8113 | 0.5571 | 0.0828 | 0.1541 | 70.75% | 86.73% | 81.74% | 75.95% | 97.72% | 85.47% | 1,748 / 3,447 | `best_stg1_epoch4.pth` | 2026-10-21 19:03:33 |
| 5 (Epoch 6) | 10.5462 | 0.5400 | 0.0795 | 0.1490 | 70.07% | 86.07% | 81.47% | 75.94% | 97.31% | 85.31% | 1,742 / 3,447 | `best_stg1_epoch5.pth` | 2026-10-22 13:58:52 |
| 6 (Epoch 7) | 10.2904 | 0.5238 | 0.0762 | 0.1441 | 69.43% | 85.78% | 81.53% | 76.17% | 97.13% | 85.38% | 1,717 / 3,447 | `best_stg1_epoch6.pth` | 2026-10-22 16:16:17 |
| 7 (Epoch 8) | 10.0367 | 0.5087 | 0.0723 | 0.1376 | 69.36% | 85.38% | 81.73% | 76.52% | 96.42% | 85.32% | 1,672 / 3,447 | `best_stg1_epoch7.pth` | 2026-10-23 14:01:17 |
| 8 (Epoch 9) | 9.8267 | 0.4938 | 0.0697 | 0.1334 | 68.82% | 85.30% | 81.17% | 76.51% | 95.66% | 85.02% | 1,659 / 3,447 | `best_stg1_epoch8.pth` | 2026-10-23 18:35:50 |
| 9 (Epoch 10) | 9.8055 | 0.5329 | 0.0999 | 0.1325 | 70.52% | 86.97% | 81.90% | 75.53% | 97.73% | 85.21% | 1,789 / 3,447 | `best_stg2.pth` | 2026-10-24 16:19:37 |
*(Rows will be recorded dynamically as each epoch completes)*

---

## Notes & Observations
- Training launched at 12:22 on 2026-10-14 under PID 20324.
- Batch size: 4, AMP enabled, num_workers: 0 (Windows optimized).
- Throughput: ~0.45s per batch, 16,349 steps per epoch.
