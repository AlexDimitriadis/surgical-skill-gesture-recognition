"""Evaluation and per-trial accuracy helpers for user-centric and trial-centric studies."""

import numpy as np

from config import DELAY, EVAL_STEP_SIZE, WINDOW_SIZE
from data_utils import create_windows_padded_start, get_one_hot_labels


def get_overall_accuracy(model, win_data_test, test_labels_reshaped):
    """Compute overall sample-level classification accuracy across all evaluation windows."""
    y_pred = model.predict(win_data_test)
    y_pred_labels = np.argmax(y_pred, axis=-1)
    y_true_labels = np.argmax(test_labels_reshaped, axis=-1)
    correct_predictions = np.sum(y_pred_labels == y_true_labels)
    total_samples = y_true_labels.shape[0]
    return correct_predictions / total_samples


def plot_user_trials2(model, user, labels_test_oh, test_input_seqs, win_data_test):
    """Compute and log per-trial classification accuracy for a test user."""
    predictions = model.predict(win_data_test)
    predicted_labels = np.argmax(predictions, axis=1)
    true_labels = np.argmax(labels_test_oh, axis=2)

    test_trials_count = len(test_input_seqs)
    prev_end_index = 5
    total_accuracy = 0.0

    for trial_idx in range(test_trials_count):
        windows_count = len(test_input_seqs[trial_idx]) - 1
        end_index = prev_end_index + windows_count

        if end_index >= len(true_labels):
            end_index = len(true_labels) - 1

        trial_predicted_labels = predicted_labels[prev_end_index:end_index]
        trial_true_labels = true_labels[prev_end_index:end_index, -1]

        percentage = np.equal(trial_predicted_labels, trial_true_labels).mean() * 100
        correct_count = int(np.sum(trial_predicted_labels == trial_true_labels))
        print(
            f"[{user}] Trial {trial_idx + 1} accuracy: {percentage:.2f}% "
            f"({prev_end_index} - {end_index}: {correct_count} / {len(trial_predicted_labels)})"
        )
        total_accuracy += percentage
        prev_end_index = end_index

    average_accuracy = total_accuracy / test_trials_count
    print(f"[{user}] Average per-trial accuracy: {average_accuracy:.2f}%")
    return average_accuracy


def evaluate_user_model(
    model,
    test_usr,
    test_input_seqs,
    test_label_seqs,
    window_size=WINDOW_SIZE,
    delay=DELAY,
):
    """Evaluate a trained model on a single user's test sequences (User-centric scheme)."""
    win_data_test, labels_test = create_windows_padded_start(
        test_input_seqs, test_label_seqs, window_size, EVAL_STEP_SIZE, delay
    )
    labels_test_oh = get_one_hot_labels(labels_test)
    test_labels_reshaped = labels_test_oh.squeeze(axis=1)

    _, eval_accuracy, f1 = model.evaluate(win_data_test, test_labels_reshaped)
    total_acc = plot_user_trials2(
        model, test_usr, labels_test_oh, test_input_seqs, win_data_test
    )
    overall_accuracy = get_overall_accuracy(model, win_data_test, test_labels_reshaped)
    return total_acc, f1, eval_accuracy, overall_accuracy


def evaluate_trial_model(
    model,
    test_input_seqs,
    test_label_seqs,
    window_size=WINDOW_SIZE,
    delay=DELAY,
):
    """Evaluate a trained model on a list of trial sequences (Trial-centric scheme)."""
    win_data_test, labels_test = create_windows_padded_start(
        test_input_seqs, test_label_seqs, window_size, EVAL_STEP_SIZE, delay
    )
    labels_test_oh = get_one_hot_labels(labels_test)
    test_labels_reshaped = labels_test_oh.squeeze(axis=1)

    _, eval_accuracy, f1 = model.evaluate(win_data_test, test_labels_reshaped)
    overall_accuracy = get_overall_accuracy(model, win_data_test, test_labels_reshaped)
    return f1, eval_accuracy, overall_accuracy
