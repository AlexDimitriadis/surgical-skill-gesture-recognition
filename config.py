"""Configuration constants, hyperparameters, and JIGSAWS Suturing GRS metadata."""

import os

# Default paths (can be overridden via CLI flags in runner scripts)
DEFAULT_DATA_PATH = os.environ.get(
    "JIGSAWS_DATA_PATH",
    os.path.join("data", "standarized_corrected_21features_10Hz.pkl"),
)
DEFAULT_MODELS_DIR = os.path.join("checkpoints", "skill_level")
DEFAULT_RESULTS_DIR = "results"

# Sliding window & sequence parameters (10 Hz kinematic data)
WINDOW_SIZE = 190       # ~19-20 seconds window
TRAIN_STEP_SIZE = 5     # Sliding window stride during training
EVAL_STEP_SIZE = 1      # Sliding window stride during evaluation
DELAY = 10              # 10 timesteps (1 second) lookahead/delay offset
NUM_FEATURES = 21       # PSM kinematic features
NUM_CLASSES = 10        # 10 surgical gestures

CLASS_NAMES = ["G1", "G2", "G3", "G4", "G5", "G6", "G8", "G9", "G10", "G11"]

# Inverse-frequency class weights computed across total dataset timesteps
TIMESTEP_COUNTS = [616, 5771, 14607, 5345, 1149, 7941, 3527, 748, 486, 2877]
TOTAL_TIMESTEPS = sum(TIMESTEP_COUNTS)

CLASS_WEIGHTS = {
    i: (1.0 / count) * (TOTAL_TIMESTEPS / 2.0)
    for i, count in enumerate(TIMESTEP_COUNTS)
}

# User-centric skill stratification (split by median user GRS = 18.8)
LOWER_SKILL_USERS = ["B", "D", "E", "G"]  # Mean GRS: 15.85
UPPER_SKILL_USERS = ["C", "F", "H", "I"]  # Mean GRS: 22.40
ALL_USERS = ["B", "C", "D", "E", "F", "G", "H", "I"]

# JIGSAWS Suturing OSATS / Global Rating Scale (GRS) annotations (39 trials)
# Columns: Trial_ID, Self-Proclaimed_Skill (N/I/E), Total_GRS, 6 OSATS sub-scores
JIGSAWS_SUTURING_GRS_DATA = """
Suturing_B001       N   13      3   2   1   2   2   3
Suturing_B002       N   17      4   2   2   3   3   3
Suturing_B003       N   14      3   2   2   2   2   3
Suturing_B004       N   10      1   1   2   3   2   1
Suturing_B005       N   12      2   2   1   3   2   2
Suturing_C001       I   26      4   4   4   5   4   5
Suturing_C002       I   20      3   3   3   4   3   4
Suturing_C003       I   26      4   4   4   5   4   5
Suturing_C004       I   30      5   5   5   5   5   5
Suturing_C005       I   17      3   2   2   3   3   4
Suturing_D001       E   14      2   2   2   3   2   3
Suturing_D002       E   18      2   3   3   4   3   3
Suturing_D003       E   14      2   2   2   3   2   3
Suturing_D004       E   8       1   1   1   2   1   2
Suturing_D005       E   15      2   2   3   3   2   3
Suturing_E001       E   17      3   2   3   3   3   3
Suturing_E002       E   20      4   2   3   4   3   4
Suturing_E003       E   19      3   2   3   4   3   4
Suturing_E004       E   19      3   2   3   4   3   4
Suturing_E005       E   19      3   2   3   4   3   4
Suturing_F001       I   24      4   4   3   4   4   5
Suturing_F002       I   26      4   4   4   5   4   5
Suturing_F003       I   29      5   5   4   5   5   5
Suturing_F004       I   24      3   4   4   5   4   4
Suturing_F005       I   29      4   5   5   5   5   5
Suturing_G001       N   13      3   1   1   3   1   4
Suturing_G002       N   18      3   2   2   4   3   4
Suturing_G003       N   13      3   2   1   2   2   3
Suturing_G004       N   21      4   3   3   4   3   4
Suturing_G005       N   23      4   3   4   4   4   4
Suturing_H001       N   14      2   2   2   3   2   3
Suturing_H003       N   25      4   4   4   5   4   4
Suturing_H004       N   19      3   3   3   4   3   3
Suturing_H005       N   21      4   3   3   4   3   4
Suturing_I001       N   17      3   3   2   3   3   3
Suturing_I002       N   23      4   4   3   4   4   4
Suturing_I003       N   17      3   2   2   3   3   4
Suturing_I004       N   23      4   4   3   4   4   4
Suturing_I005       N   19      3   3   3   4   3   3
"""
