# Does Surgical Skill Level Affect Automated Gesture Recognition? An LSTM Case Study

Official code repository for the **CRAS 2025** paper:

> **Does Surgical Skill Level Affect Automated Gesture Recognition? An LSTM Case Study.**  
> *A. Dimitriadis¹, G. P. Moustris², and C. S. Tzafestas¹*  
> ¹ National Technical University of Athens, Greece  
> ² Athena Research Center, Institute of Robotics, Athens, Greece

---

## Overview

This study investigates how surgeon expertise—quantified via Objective Structured Assessment of Technical Skill (OSATS) **Global Rating Scale (GRS)** scores—impacts online surgical gesture recognition from robotic kinematic data. Using the **Suturing** task of the [JIGSAWS dataset](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/) (8 subjects `B`–`I`, 39 trials, 10 surgical gestures, 21 Patient Side Manipulator kinematic features downsampled to 10 Hz), we evaluate an **LSTM + Multi-Head Self-Attention** classifier across three skill pools: **Lower (L)**, **Upper (U)**, and **Mixed (M = U + L)** under two stratification schemes:

1. **User-Centric Stratification:** Surgeons are grouped by their mean GRS across trials relative to the median (`18.8`):
   - **Lower (`L`):** Users `B`, `D`, `E`, `G` (mean GRS: `15.85`)
   - **Upper (`U`):** Users `C`, `F`, `H`, `I` (mean GRS: `22.40`)
2. **Trial-Centric Stratification:** Each of the 39 trials is individually assigned to **Lower** (`GRS < 19.0`, 17 trials) or **Upper** (`GRS >= 19.0`, 22 trials) regardless of the user, evaluated via 4-fold cross-validation.

---

## Model Architecture

Online gesture recognition operates on a causal sliding window of `190` timesteps (~19–20 seconds at 10 Hz) with up to `10` timesteps (1 second) of lookahead:

- `Input (190 × 21)` → `LSTM (256 units, return_sequences=True, L2=0.0036)` → `Masking (-1)` → `Dropout (0.2)`
- `MultiHeadAttention (4 heads, key_dim=64)` → `Feed-Forward Network (2048 ReLU → 256)`
- Residual addition + `LayerNormalization`
- `LSTM (32 units, L2=0.001)` → `Dropout (0.2)` → `Dense (10, Softmax)`

Trained with `AdamW (lr=2e-4)`, inverse-frequency class weights, batch size `32`, and early stopping on validation loss (`patience=10`).

---

## Repository Structure

```text
.
├── config.py                # Hyperparameters, class weights, user groups, and JIGSAWS GRS table
├── data_utils.py            # Dataset loader, z-score normalization, sliding windows, user & trial splits
├── model.py                 # LSTM + Multi-Head Attention network and custom F1Score metric
├── utils.py                 # User-centric and trial-centric evaluation utilities
├── train_user_centric.py    # Runner for User-Centric experiments (Table I)
├── train_trial_centric.py   # Runner for Trial-Centric experiments (Table II)
├── visualize_grs.py         # Generates GRS distributions (Fig. 2) and result heatmaps
└── requirements.txt         # Python dependencies
```

---

## Setup & Dataset

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Dataset placement:**
   Place the standardized 10 Hz JIGSAWS Suturing pickle file at:
   ```text
   data/standarized_corrected_21features_10Hz.pkl
   ```
   *(Or pass `--data-path /path/to/standarized_corrected_21features_10Hz.pkl` to the runner scripts, or set the `JIGSAWS_DATA_PATH` environment variable.)*

   ### Expected Pickle Dataset Format

   The `.pkl` file (loaded with `pickle.load(..., encoding="latin-1")`) must store a Python `dict` with the following structure:

   ```python
   {
       "dataset_name": str,                     # e.g., "Suturing"
       "classes": list[str],                    # 10 gesture classes: ["G1", "G2", "G3", "G4", "G5", "G6", "G8", "G9", "G10", "G11"]
       "num_classes": int,                      # 10
       "col_names": list[str],                  # Names of the 21 kinematic features (+ label column)
       "all_users": list[str],                  # ["B", "C", "D", "E", "F", "G", "H", "I"]
       "all_trial_names": list[str],            # 39 trial IDs, e.g., ["Suturing_B001", ..., "Suturing_I005"]
       "user_to_trial_names": dict[str, list],  # e.g., {"B": ["Suturing_B001", "Suturing_B002", ...], ...}
       "all_data": dict[str, np.ndarray],       # Maps each trial_name -> 2-D array of shape (T, 22)
   }
   ```

   - **Trial arrays (`all_data[trial_name]`):** 2-D NumPy array of shape `(T, 22)` downsampled to **10 Hz**, where `T` is the number of timesteps in that trial:
     - `seq[:, :-1]` (first 21 columns): PSM kinematic features (`float`), z-score normalized per trial during preprocessing (`prepare_raw_seq`).
     - `seq[:, -1]` (last column): integer gesture label in `0..9` (`int`), corresponding to `G1`–`G6`, `G8`–`G11`.
   - **Trial naming:** Keys in `all_data` and `user_to_trial_names` must match the JIGSAWS Suturing naming convention used in `config.py` (e.g., `Suturing_B001` through `Suturing_I005`; note that `Suturing_H002` is absent in JIGSAWS, giving 39 trials total).
   - **Required keys at runtime:** `all_data`, `all_users`, and `user_to_trial_names` are accessed directly by the scripts; the remaining keys are descriptive metadata.

---

## Running Experiments

### 1. User-Centric Experiments (`train_user_centric.py` — Table I)

- **Intra-class Leave-One-User-Out CV (`L → L`, `U → U`, `M → M`):**
  ```bash
  python train_user_centric.py --mode intra --train-group lower
  python train_user_centric.py --mode intra --train-group upper
  python train_user_centric.py --mode intra --train-group mixed
  ```

- **Inter-class cross-skill evaluation (`L → U`, `U → L`):**
  ```bash
  python train_user_centric.py --mode inter --train-group lower
  python train_user_centric.py --mode inter --train-group upper
  ```

- **Mixed training evaluated on a target skill group (`M → L`, `M → U`):**
  ```bash
  python train_user_centric.py --mode mixed_to_group --eval-group lower
  python train_user_centric.py --mode mixed_to_group --eval-group upper
  ```

- **Evaluate a saved single-class LOOCV checkpoint on Mixed (`L → M`, `U → M`):**
  ```bash
  python train_user_centric.py --mode eval_mixed --train-group upper --held-out-user I \
      --model-path checkpoints/skill_level/I_out_2RangeDiv_CFHI.keras
  ```

---

### 2. Trial-Centric Experiments (`train_trial_centric.py` — Table II)

- **Intra-class 4-fold CV (`L → L`, `U → U`):**
  ```bash
  python train_trial_centric.py --mode intra --skill-group below_median
  python train_trial_centric.py --mode intra --skill-group above_median
  ```

- **Inter-class evaluation (`L → U`, `U → L`):**
  ```bash
  python train_trial_centric.py --mode inter --skill-group below_median
  python train_trial_centric.py --mode inter --skill-group above_median
  ```

- **Mixed training evaluated on held-out folds (`M → L`, `M → U`):**
  ```bash
  python train_trial_centric.py --mode mixed_train --skill-group below_median
  python train_trial_centric.py --mode mixed_train --skill-group above_median
  ```

- **Evaluate saved intra-class fold checkpoints on Mixed (`L → M`, `U → M`):**
  ```bash
  python train_trial_centric.py --mode eval_mixed --skill-group below_median
  python train_trial_centric.py --mode eval_mixed --skill-group above_median
  ```

---

### 3. Generating Figures (`visualize_grs.py`)

No dataset pickle is required to reproduce the GRS distribution figures and result heatmaps:

```bash
# Generate Paper Fig. 2 (User GRS bar chart & sorted Trial GRS plot)
python visualize_grs.py --plot fig2 --save-dir figures

# Generate all GRS and result visualizations
python visualize_grs.py --plot all --save-dir figures --no-show
```

---

## Summary of Paper Results

### Table I: User-Centric Classification Accuracy (%)

| Train \ Test | Lower | Upper | Mixed |
| :--- | :---: | :---: | :---: |
| **Lower** | 69.44 | 81.12 | 74.67 |
| **Upper** | 71.57 | 83.86 | 77.61 |
| **Mixed** | 78.39 | **84.50** | 81.50 |

### Table II: Trial-Centric Classification Accuracy (%)

| Train \ Test | Lower | Upper | Mixed |
| :--- | :---: | :---: | :---: |
| **Lower** | 76.06 | 86.10 | 79.80 |
| **Upper** | 75.32 | 88.15 | 80.96 |
| **Mixed** | 78.32 | **88.55** | 83.43 |

---

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{dimitriadis2025surgical,
  title     = {Does Surgical Skill Level Affect Automated Gesture Recognition? An LSTM Case Study.},
  author    = {Dimitriadis, A. and Moustris, G. P. and Tzafestas, C. S.},
  booktitle = {Joint Workshop on New Technologies for Computer/Robot Assisted Surgery (CRAS)},
  year      = {2025}
}
```
