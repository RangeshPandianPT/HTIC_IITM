# 🚀 Quickstart Guide: Running D-FINE on Google Colab / Kaggle

This guide explains how to use your packaged dataset and turnkey Jupyter Notebook to train **D-FINE Nano** at cloud speeds (12–18 minutes per epoch).

---

## 📦 What Was Prepared in Your Workspace

1. **Jupyter Notebook:** [DFINE_HTIC_Colab_Kaggle_Training.ipynb](file:///d:/HTIC/DFINE_HTIC_Colab_Kaggle_Training.ipynb)
   * Pre-configured with D-FINE installation, cloud GPU tuning (`batch_size=32`), auto-extraction, and Google Drive auto-backup.
2. **Packaged Dataset Archive:** [htic_coco_dataset.zip](file:///d:/HTIC/htic_coco_dataset.zip) (610.9 MB)
   * Contains all 82,585 images (`train`, `val`, `test`), COCO annotations (`instances_train.json`, `instances_val.json`), and your **Epoch 1 checkpoint** (`last_epoch1.pth`, 73.8% mAP).

---

## Option A: Running on Google Colab (Recommended)

### Step 1: Open Google Colab & Upload Files
1. Go to [colab.research.google.com](https://colab.research.google.com/).
2. Click **File** ➔ **Upload notebook**, and select:
   * `DFINE_HTIC_Colab_Kaggle_Training.ipynb`
3. Upload `htic_coco_dataset.zip`:
   * **Best Method (Persistent):** Upload `htic_coco_dataset.zip` to your **Google Drive** root or a folder named `HTIC`.
   * **Direct Method:** In the left sidebar of Colab, click the **Files 📁 icon** and drag-and-drop `htic_coco_dataset.zip` directly into `/content/`.

### Step 2: Enable GPU Accelerator
1. In Colab, click **Runtime** ➔ **Change runtime type**.
2. Under *Hardware accelerator*, select **T4 GPU** (or **A100 / L4** if you have Colab Pro).
3. Click **Save**.

### Step 3: Run the Notebook
* Simply run each cell sequentially (**Shift + Enter**):
  * **Cell 1:** Verifies the assigned GPU (`Tesla T4` with 16 GB VRAM).
  * **Cell 2:** Mounts your Google Drive (recommended to save trained weights).
  * **Cell 3:** Clones D-FINE and installs required libraries.
  * **Cell 4:** Automatically extracts `htic_coco_dataset.zip`.
  * **Cell 5:** Sets up cloud-optimized configurations (`batch_size=32` instead of 16).
  * **Cell 6:** Resumes training directly from your **Epoch 1 checkpoint** (`last_epoch1.pth`) for 10 epochs.
  * **Cell 7:** Backs up the best checkpoints and evaluation logs directly to Google Drive.
  * **Cell 8:** Visualizes detections on unseen test images.

---

## Option B: Running on Kaggle Notebooks

1. Go to [kaggle.com/code](https://www.kaggle.com/code) and click **New Notebook**.
2. In the right panel under **Notebook options**:
   * Turn **Accelerator** to **GPU T4 x 2** or **GPU P100**.
   * Turn **Internet** to **On**.
3. Upload dataset:
   * Go to [kaggle.com/datasets](https://www.kaggle.com/datasets) ➔ **New Dataset**.
   * Upload `htic_coco_dataset.zip` and name it `htic-vessel-dataset`.
   * In your notebook, click **Add Input** and select your dataset.
4. Upload or paste the cells from `DFINE_HTIC_Colab_Kaggle_Training.ipynb` and click **Run All**.

---

## ⚡ Speed & Resource Expectations

| Hardware | Batch Size | Time Per Epoch | 10 Epochs Total |
| :--- | :---: | :---: | :---: |
| **Local RTX 3050 (4 GB)** | 16 | ~2h 45m | ~27 hours |
| **Google Colab (T4 16 GB)** | 32 | **~15 – 18 min** | **~2.5 – 3 hours** |
| **Google Colab (A100 40 GB)** | 64 | **~6 – 8 min** | **~1 hour** |
