"""Dataset loading, sequence normalization, sliding window generation, and skill splits."""

from collections import defaultdict
import itertools
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences

from config import (
    DELAY,
    JIGSAWS_SUTURING_GRS_DATA,
    NUM_CLASSES,
    TRAIN_STEP_SIZE,
    WINDOW_SIZE,
)


def load_dataset(pkl_path):
    """Load the standardized JIGSAWS pickle dictionary."""
    with open(pkl_path, "rb") as f:
        data_dict = pickle.load(f, encoding="latin-1")

    print("Loaded from dictionary:")
    for field_name in data_dict.keys():
        print(f"\t{field_name},")
    return data_dict


# ---------------------------------------------------------------------------
# Sequence normalization & label encoding
# ---------------------------------------------------------------------------

def normalize_seq(seq):
    """Normalize a 2-D sequence [duration, size] to zero mean and unit variance per column."""
    mu = seq.mean(axis=0, keepdims=True)
    sigma = seq.std(axis=0, keepdims=True)
    normalized_seq = (seq - mu) / sigma
    return normalized_seq


def prepare_raw_seq(seq):
    """Split a raw sequence [duration, num_inputs + 1] into normalized inputs and integer labels."""
    input_seq = seq[:, :-1].astype(float)
    input_seq = normalize_seq(input_seq).astype(float)
    label_seq = seq[:, -1:].astype(int)
    return input_seq, label_seq


def prepare_seq_list(seqs):
    """Apply prepare_raw_seq across a list of raw trial sequences."""
    input_seqs, label_seqs = zip(*[prepare_raw_seq(seq) for seq in seqs])
    return input_seqs, label_seqs


def one_hot(labels, num_classes=NUM_CLASSES):
    """Convert a 1-D array of nonnegative integer labels to one-hot encodings."""
    num_samples = labels.shape[0]
    one_hot_encoding = np.zeros((num_samples, num_classes), dtype=int)

    for i, label in enumerate(labels):
        if 0 <= label <= num_classes:
            one_hot_encoding[i, label] = 1

    return one_hot_encoding


def get_one_hot_labels(padded_labels_array, num_classes=NUM_CLASSES):
    """Convert an array of label sequences to one-hot encoded arrays."""
    oh_labels_array = []
    for label_seq in padded_labels_array:
        flattened_array = label_seq.flatten()
        oh_labels = one_hot(flattened_array, num_classes)
        oh_labels_array.append(oh_labels)

    return np.array(oh_labels_array)


# ---------------------------------------------------------------------------
# Sliding window generation
# ---------------------------------------------------------------------------

def create_windows_padded_start(data, labels, window_size, step, delay):
    """Create post-padded causal sliding windows (padded with -1) and delayed target labels."""
    data_windows = []
    window_labels = []
    for i in range(len(data)):
        for j in range(0, len(data[i]), step):
            padded_window = pad_sequences(
                [data[i][: j + 1]],
                maxlen=window_size,
                padding="post",
                value=-1,
                dtype=np.float32,
            )[0]
            window_label = labels[i][j - delay]
            data_windows.append(padded_window)
            window_labels.append(window_label)

    return np.array(data_windows), np.array(window_labels)


def prepare_data(
    train_input_seqs,
    train_label_seqs,
    window_size=WINDOW_SIZE,
    step_size=TRAIN_STEP_SIZE,
    delay=DELAY,
    test_size=0.15,
    random_state=42,
):
    """Generate sliding windows from training trials and create a stratified train/val split."""
    win_data_train, labels_train = create_windows_padded_start(
        train_input_seqs, train_label_seqs, window_size, step_size, delay
    )
    labels_train_oh = get_one_hot_labels(labels_train)

    print("Windowed train data shape:", win_data_train.shape)
    print("One-hot labels shape:", labels_train_oh.shape)

    labels_reshaped = labels_train_oh.squeeze(axis=1)

    X_train, X_val, y_train, y_val = train_test_split(
        win_data_train,
        labels_reshaped,
        stratify=labels_reshaped,
        random_state=random_state,
        test_size=test_size,
    )

    print("Validation X shape:", X_val.shape)
    print("Validation y shape:", y_val.shape)

    return X_train, X_val, y_train, y_val


# ---------------------------------------------------------------------------
# User-centric data splits
# ---------------------------------------------------------------------------

def get_seqs_by_user(data_dict, user):
    """Get a sorted list of trial sequences corresponding to a single user."""
    trial_names = sorted(data_dict["user_to_trial_names"][user])
    return [data_dict["all_data"][trial_name] for trial_name in trial_names]


def get_splits(data_dict, test_users, exclude_users=None, verbose=False):
    """Split sequences into training and testing sets by user, optionally excluding users."""
    if isinstance(test_users, str):
        test_users = [test_users]
    if exclude_users is None:
        exclude_users = []

    available_users = [u for u in data_dict["all_users"] if u not in exclude_users]
    train_users = [u for u in available_users if u not in test_users]

    if verbose:
        print("******** TEST USERS ********")
        for test_user in test_users:
            print(test_user, sorted(data_dict["user_to_trial_names"][test_user]))
        print("******** TRAIN USERS ********")
        for train_user in train_users:
            print(train_user, sorted(data_dict["user_to_trial_names"][train_user]))

    train_seqs = list(
        itertools.chain(*[get_seqs_by_user(data_dict, user) for user in train_users])
    )
    test_seqs = list(
        itertools.chain(*[get_seqs_by_user(data_dict, user) for user in test_users])
    )
    return train_seqs, test_seqs


# ---------------------------------------------------------------------------
# Trial-centric GRS parsing & k-fold splits
# ---------------------------------------------------------------------------

def process_grs_data(raw_grs_data=JIGSAWS_SUTURING_GRS_DATA):
    """Parse raw JIGSAWS GRS text table into trial names, GRS values, and user mappings."""
    trial_names = []
    grs_values = []
    user_to_trials = defaultdict(list)

    for line in raw_grs_data.strip().split("\n"):
        parts = line.split()
        trial_name = parts[0]
        user = trial_name.split("_")[1][0]
        val = int(parts[2])

        trial_names.append(trial_name)
        grs_values.append(val)
        user_to_trials[user].append(trial_name)

    return trial_names, grs_values, user_to_trials


def k_fold_cross_validation(trials, k=4):
    """Split a list of trial names into k sequential (train_trials, test_trials) folds."""
    folds = []
    num_trials = len(trials)
    fold_size = num_trials // k
    remainder = num_trials % k

    start = 0
    for i in range(k):
        end = start + fold_size + (1 if i < remainder else 0)
        test_trials = trials[start:end]
        train_trials = [trial for trial in trials if trial not in test_trials]
        folds.append((train_trials, test_trials))
        start = end
    return folds


def build_trial_fold_dict(raw_grs_data=JIGSAWS_SUTURING_GRS_DATA, k=4):
    """Build trial-centric skill splits (above_median >= 19, below_median < 19) and k-folds."""
    trial_names, grs_values, _ = process_grs_data(raw_grs_data)
    median_value = float(np.median(grs_values))

    trials_above_median = [
        t for t, v in zip(trial_names, grs_values) if v >= median_value
    ]
    trials_below_median = [
        t for t, v in zip(trial_names, grs_values) if v < median_value
    ]

    return {
        "median_value": median_value,
        "above_median": k_fold_cross_validation(trials_above_median, k=k),
        "below_median": k_fold_cross_validation(trials_below_median, k=k),
        "all_above": trials_above_median,
        "all_below": trials_below_median,
    }


def get_seqs_by_trial_names(data_dict, trial_names):
    """Retrieve raw trial sequences from data_dict given a list of trial names."""
    return [data_dict["all_data"][trial_name] for trial_name in trial_names]


def get_splits_trial_fold(data_dict, fold_dict, set_name, fold_number):
    """Get (train_seqs, test_seqs) for a specific fold within 'below_median' or 'above_median'."""
    train_names = fold_dict[set_name][fold_number][0]
    test_names = fold_dict[set_name][fold_number][1]
    print("Train trials:", train_names)
    print("Test trials:", test_names)

    train_seqs = get_seqs_by_trial_names(data_dict, train_names)
    test_seqs = get_seqs_by_trial_names(data_dict, test_names)
    return train_seqs, test_seqs


def get_splits_trial_fold_all(data_dict, fold_dict, set_name, fold_number):
    """Train on (k-1) folds of `set_name` + all trials of the opposite skill class; test on held-out fold."""
    selected_in_group = fold_dict[set_name][fold_number][0]
    opposite_all = (
        fold_dict["all_above"] if set_name == "below_median" else fold_dict["all_below"]
    )
    train_names = selected_in_group + opposite_all
    test_names = fold_dict[set_name][fold_number][1]

    print("Train trials (Mixed):", train_names)
    print("Test trials:", test_names)

    train_seqs = get_seqs_by_trial_names(data_dict, train_names)
    test_seqs = get_seqs_by_trial_names(data_dict, test_names)
    return train_seqs, test_seqs
