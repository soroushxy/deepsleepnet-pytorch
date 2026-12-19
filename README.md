# DeepSleepNet: Automatic Sleep Stage Scoring in PyTorch & MNE

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A faithful PyTorch and MNE-Python implementation of **DeepSleepNet** for automatic sleep stage scoring from raw single-channel EEG (`EEG Fpz-Cz`), closely following the architecture and two-step training protocol proposed by **Supratak et al. (2017)**:

> **Supratak, A., Dong, H., Wu, C., & Guo, Y. (2017).**  
> *DeepSleepNet: a Model for Automatic Sleep Stage Scoring based on Raw Single-Channel EEG and Deep Learning.*  
> **IEEE Transactions on Neural Systems and Rehabilitation Engineering**, 25(11), 1998–2008.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Model Architecture & Training Pipeline](#model-architecture--training-pipeline)
- [Results](#results)
- [Citation](#citation)
- [License](#license)

---

## Overview

Automated sleep staging classifies 30-second polysomnography (PSG) epochs into five AASM sleep stages (**W**, **N1**, **N2**, **N3**, **REM**). DeepSleepNet eliminates hand-crafted feature engineering by combining:

1. **Dual-Scale Representation Learning (Two-Branch 1D CNN):** Parallel small-filter and large-filter 1D convolutional branches extract both fine-grained temporal transients (e.g., sleep spindles, K-complexes) and coarse frequency characteristics (e.g., delta, theta, and alpha rhythms) directly from raw 3,000-sample (30 s @ 100 Hz) EEG epochs.
2. **Sequence Residual Learning (BiLSTM + Residual Shortcut):** A 2-layer Bidirectional LSTM models inter-epoch sleep transition dynamics across consecutive 25-epoch sequences, paired with a linear + BatchNorm residual shortcut connection.
3. **Two-Step Training with Subject-Wise Cross-Validation:** Pre-training on class-balanced epochs (`BalancedEpochDataset`) followed by end-to-end sequential fine-tuning (`SequentialEpochDataset`) under strict subject-exclusive 20-fold cross-validation (`get_subject_kfold_splits`).

---

## Repository Structure

```text
DeepSleepNet/
├── DeepSleepNet_PyTorch.ipynb   # Main pipeline: preprocessing, model, 2-step training, CV & plots
├── loading.ipynb                # Exploratory data download utilities (PhysioNet / MNE / Kaggle API)
├── downloader.py                # Automated Sleep-EDF (20 subjects, SC400–SC419) Kaggle downloader
├── requirements.txt             # Python package dependencies
├── LICENSE                      # MIT License (Copyright Soroush Bayat)
├── .gitignore                   # Excludes datasets, checkpoints, and cache files
├── README.md                    # Project documentation
│
├── sleep_edf_20/                # [gitignored] Full 20-subject Sleep-EDF Cassette EDF files
├── sleep_data/                  # [gitignored] Sample EDF files for quick testing
└── checkpoints/                 # [gitignored] Saved model checkpoints (.pt)
```

---

## Quick Start

### 1. Clone the Repository & Install Dependencies

```bash
git clone https://github.com/soroushxy/deepsleepnet-pytorch.git
cd deepsleepnet-pytorch
pip install -r requirements.txt
```

### 2. Download the Sleep-EDF Dataset

The target dataset is the **Sleep-EDF Expanded (Sleep Cassette)** subset covering subjects `SC400`–`SC419` (20 subjects, 39 PSG + Hypnogram recording pairs).

Configure your Kaggle credentials (via `~/.kaggle/kaggle.json`, `~/.kaggle/access_token`, or `KAGGLE_API_TOKEN`) and run:

```bash
python downloader.py
```

`downloader.py` queries the Kaggle dataset `iamommpatel/physiobank-database-sleep-edfx-cassette`, filters for `SC400`–`SC419` `.edf` files, extracts any compressed archives, and saves them into `sleep_edf_20/`. *(Note: `TARGET_DIR` in `downloader.py` defaults to `d:/articles/sleep cls/DeepSleepNet/sleep_edf_20`; update that path if running from another location.)*

For smaller smoke tests or alternative download methods (direct PhysioNet URLs, `mne.datasets.sleep_physionet`, or `labibmh/sleepedf-78` into `./sleep_data`), see `loading.ipynb`.

### 3. Preprocessing, Training & Evaluation

Launch Jupyter and run `DeepSleepNet_PyTorch.ipynb` end-to-end:

```bash
jupyter notebook DeepSleepNet_PyTorch.ipynb
```

Inside `DeepSleepNet_PyTorch.ipynb`:
- `Config.data_dir` automatically selects `./sleep_edf_20` if present, otherwise falling back to `./sleep_data`.
- `load_sleep_physionet_recordings()` extracts single-channel `EEG Fpz-Cz` (100 Hz), maps R&K annotations to the 5-class AASM standard (`W: 0`, `N1: 1`, `N2: 2`, `N3/4 -> N3: 3`, `REM: 4`; excluding movement and `'?'`), trims Wake periods to at most 30 minutes (60 epochs) before sleep onset and after sleep end, and applies per-recording z-score normalization—yielding **39 recordings across 20 unique subjects (42,308 epochs)**.
- By default, Cell 12 sets `max_folds_to_run=1` for a fast single-fold demonstration. Set `max_folds_to_run=None` in `run_subject_cross_validation(...)` to execute the full 20-fold subject-wise cross-validation.

---

## Model Architecture & Training Pipeline

### Architecture Summary (`DeepSleepNet` — 22,778,757 Parameters)

```text
                             +-----------------------------+
                             |   Raw Single-Channel EEG    |
                             |      (1, 3000 samples)      |
                             +--------------+--------------+
                                            |
                    +-----------------------+-----------------------+
                    |                                               |
         [Branch 1: TemporalCNNBranch]                  [Branch 2: FrequencyCNNBranch]
       Conv1d(1->64, k=50, s=6, bias=F)               Conv1d(1->64, k=400, s=50, bias=F)
       BatchNorm1d + ReLU                             BatchNorm1d + ReLU
       MaxPool1d(k=8, s=8) + Dropout(0.5)             MaxPool1d(k=4, s=4) + Dropout(0.5)
       3x [Conv1d(128, k=8, 'same') + BN + ReLU]      3x [Conv1d(128, k=6, 'same') + BN + ReLU]
       MaxPool1d(k=4, s=4)                            MaxPool1d(k=2, s=2)
       Flatten -> 1920-dim                            Flatten -> 768-dim
                    |                                               |
                    +-----------------------+-----------------------+
                                            |
                                 [Concatenate: 2688-dim]
                                      + Dropout(0.5)
                                            |
                    +-----------------------+-----------------------+
                    |                                               |
         [Residual Shortcut]                             [Sequence Learning]
       Linear(2688 -> 1024, bias=F)                   2-Layer Bidirectional LSTM
       BatchNorm1d(1024)                              Hidden: 512 each (1024 total), dropout=0.5
       (No non-linear activation)                     Zero initial state per sequence batch (N=25)
                    |                                               |
                    +-----------------------+-----------------------+
                                            |
                                  [Element-wise Addition]
                                        + Dropout(0.5)
                                            |
                                     Linear(1024 -> 5)
                                   [5-Class Sleep Stage]
```

*Batch normalization layers across the network use `eps=1e-5` and `momentum=0.001`, matching the TensorFlow/DeepSleepNet specification.*

### Two-Step Training Hyperparameters (`Config`)

| Stage | Model | Dataset & Batching | Optimizer & Regularization | Early Stopping |
| :--- | :--- | :--- | :--- | :--- |
| **Step 1: Pre-training** | `DeepFeatureNet` (CNN + Linear head) | `BalancedEpochDataset` (minority-class oversampling per epoch), `batch_size=100` | `Adam(lr=1e-4, betas=(0.9, 0.999))`; selective L2 `weight_decay=1e-3` on `branch1.conv1` and `branch2.conv1` only (`0.0` elsewhere) | Validation `MF1` (`patience=20`, `max_epochs=100`) |
| **Step 2: Fine-tuning** | `DeepSleepNet` (CNN weights transferred + Shortcut + BiLSTM) | `SequentialEpochDataset` (`seq_len=25`, `batch_size=10` sequences = 250 epochs/batch, stateless) | `Adam(betas=(0.9, 0.999))` with `lr=1e-6` (CNN) and `lr=1e-4` (shortcut, BiLSTM, classifier); grad clip `max_norm=10.0` | Validation `MF1` (`patience=25`, `max_epochs=200`) |

---

## Results

The metrics below are taken directly from the executed evaluation cell (`run_subject_cross_validation(..., max_folds_to_run=1)`, Fold 01/20: 19 training subjects / 37 recordings, 1 validation subject / 2 recordings, 1,950 evaluated epochs) in `DeepSleepNet_PyTorch.ipynb` on an NVIDIA GeForce RTX 4060 Laptop GPU.

### Fold 01 Overall Performance Summary

| Metric | Value |
| :--- | :---: |
| **Overall Accuracy (ACC)** | **84.77%** |
| **Macro F1-Score (MF1)** | **77.69%** |
| **Cohen's Kappa ($\kappa$)** | **0.7977** |
| **Step 1 Best Val MF1** | 77.51% (Epoch 48; early stopped at Epoch 68) |
| **Step 2 Best Val MF1** | 77.69% (Epoch 6; early stopped at Epoch 31) |

### Fold 01 Per-Stage Classification Report

| Sleep Stage | Precision | Recall | F1-Score | Support (Epochs) |
| :--- | :---: | :---: | :---: | :---: |
| **W (Wake)** | 0.9392 | 0.8754 | 0.9062 | 353 |
| **N1** | 0.4634 | 0.3248 | 0.3819 | 117 |
| **N2** | 0.7786 | 0.9599 | 0.8598 | 623 |
| **N3** | 0.9856 | 0.7930 | 0.8789 | 517 |
| **REM** | 0.8394 | 0.8765 | 0.8576 | 340 |
| **Macro Avg** | **0.8013** | **0.7659** | **0.7769** | **1,950** |
| **Weighted Avg** | **0.8543** | **0.8477** | **0.8442** | **1,950** |

*Note: Cell 12 also generates a normalized confusion matrix heatmap and a 5-hour (600-epoch) clinical hypnogram comparison plot. In the standalone Fold 00 demonstration cells (Cells 8 & 10), Step 1 reached 76.87% Val MF1 (Epoch 37) and Step 2 reached 78.98% Val MF1 / 86.00% Val Acc (Epoch 13).*

---

## Citation

If you use this implementation in your research, please cite the original DeepSleepNet paper:

```bibtex
@article{supratak2017deepsleepnet,
  title={DeepSleepNet: a model for automatic sleep stage scoring based on raw single-channel EEG},
  author={Supratak, Akara and Dong, Hao and Wu, Chao and Guo, Yike},
  journal={IEEE Transactions on Neural Systems and Rehabilitation Engineering},
  volume={25},
  number={11},
  pages={1998--2008},
  year={2017},
  publisher={IEEE}
}
```

---

## License

This project is released under the [MIT License](LICENSE) — Copyright (c) 2026 Soroush Bayat.
