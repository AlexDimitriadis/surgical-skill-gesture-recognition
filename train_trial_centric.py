"""Runner for Trial-Centric skill stratification experiments (Table II in CRAS 2025 paper).

Each of the 39 JIGSAWS Suturing trials is stratified by the median trial GRS (19.0):
  - below_median (Lower Skill, GRS < 19) : 4 folds
  - above_median (Upper Skill, GRS >= 19): 4 folds

Supported modes:
  - intra       : 4-fold cross-validation within 'below_median' or 'above_median'
  - inter       : Train on all trials of one skill class, evaluate on all trials of the other
  - mixed_train : Train on (3 folds of target class + all trials of opposite class), test on held-out fold
  - eval_mixed  : Evaluate saved intra-class fold checkpoint(s) on Mixed (all opposite folds + held-out fold)
"""

import argparse
import os

from config import (
    CLASS_WEIGHTS,
    DEFAULT_DATA_PATH,
    DEFAULT_MODELS_DIR,
    DELAY,
    NUM_CLASSES,
    NUM_FEATURES,
    TRAIN_STEP_SIZE,
    WINDOW_SIZE,
)
from data_utils import (
    build_trial_fold_dict,
    get_seqs_by_trial_names,
    get_splits_trial_fold,
    get_splits_trial_fold_all,
    load_dataset,
    prepare_data,
    prepare_seq_list,
)
from model import create_and_train_lstm_attention_model, load_saved_model
from utils import evaluate_trial_model


SHORT_TAG = {
    "below_median": "below",
    "above_median": "above",
}


def run_intra_kfold(data_dict, fold_dict, skill_group, folds, models_dir, window_size, delay, epochs):
    """4-fold CV within below_median or above_median trials (Cells 41, 44-45)."""
    os.makedirs(models_dir, exist_ok=True)
    tag = SHORT_TAG[skill_group]
    total_eval = 0.0

    for fold_idx in folds:
        print(f"\n=== Intra-Class Trial Fold {fold_idx} ({skill_group}) ===")
        train_seqs, test_seqs = get_splits_trial_fold(data_dict, fold_dict, skill_group, fold_idx)
        train_inputs, train_labels = prepare_seq_list(train_seqs)
        test_inputs, test_labels = prepare_seq_list(test_seqs)

        X_train, X_val, y_train, y_val = prepare_data(
            train_inputs, train_labels, window_size, TRAIN_STEP_SIZE, delay
        )
        model = create_and_train_lstm_attention_model(
            X_train,
            y_train,
            X_val,
            y_val,
            CLASS_WEIGHTS,
            window_size=window_size,
            num_features=NUM_FEATURES,
            num_classes=NUM_CLASSES,
            epochs=epochs,
        )

        ckpt_path = os.path.join(models_dir, f"perTrial_{tag}_{fold_idx}.keras")
        model.save(ckpt_path)

        f1, eval_acc, overall_acc = evaluate_trial_model(
            model, test_inputs, test_labels, window_size, delay
        )
        print(
            f"Fold {fold_idx} ({skill_group}): Eval Accuracy: {eval_acc:.4f} | "
            f"Overall Accuracy: {overall_acc:.4f} | F1 Score: {f1:.4f}"
        )
        total_eval += eval_acc

    print(f"\nAverage Intra-Class Eval Accuracy ({skill_group}): {total_eval / len(folds):.4f}")


def run_inter_all(data_dict, fold_dict, skill_group, models_dir, window_size, delay, epochs):
    """Train on all trials of one skill class (all_below or all_above), test on the opposite class (Cell 47)."""
    os.makedirs(models_dir, exist_ok=True)
    tag = SHORT_TAG[skill_group]

    train_key = "all_below" if skill_group == "below_median" else "all_above"
    test_key = "all_above" if skill_group == "below_median" else "all_below"

    train_seqs = get_seqs_by_trial_names(data_dict, fold_dict[train_key])
    test_seqs = get_seqs_by_trial_names(data_dict, fold_dict[test_key])

    train_inputs, train_labels = prepare_seq_list(train_seqs)
    test_inputs, test_labels = prepare_seq_list(test_seqs)

    X_train, X_val, y_train, y_val = prepare_data(
        train_inputs, train_labels, window_size, TRAIN_STEP_SIZE, delay
    )
    model = create_and_train_lstm_attention_model(
        X_train,
        y_train,
        X_val,
        y_val,
        CLASS_WEIGHTS,
        window_size=window_size,
        num_features=NUM_FEATURES,
        num_classes=NUM_CLASSES,
        epochs=epochs,
    )

    ckpt_path = os.path.join(models_dir, f"perTrial_all_{tag}.keras")
    model.save(ckpt_path)

    f1, eval_acc, overall_acc = evaluate_trial_model(
        model, test_inputs, test_labels, window_size, delay
    )
    print(
        f"Inter-Class ({train_key} -> {test_key}): Eval Accuracy: {eval_acc:.4f} | "
        f"Overall Accuracy: {overall_acc:.4f} | F1 Score: {f1:.4f}"
    )


def run_mixed_train_kfold(data_dict, fold_dict, skill_group, folds, models_dir, window_size, delay, epochs):
    """Train on (opposite skill class + 3 folds of skill_group), evaluate on held-out fold (Cell 50)."""
    os.makedirs(models_dir, exist_ok=True)
    tag = SHORT_TAG[skill_group]
    total_eval = 0.0

    for fold_idx in folds:
        print(f"\n=== Mixed Training -> Held-out Fold {fold_idx} ({skill_group}) ===")
        train_seqs, test_seqs = get_splits_trial_fold_all(
            data_dict, fold_dict, skill_group, fold_idx
        )
        train_inputs, train_labels = prepare_seq_list(train_seqs)
        test_inputs, test_labels = prepare_seq_list(test_seqs)

        X_train, X_val, y_train, y_val = prepare_data(
            train_inputs, train_labels, window_size, TRAIN_STEP_SIZE, delay
        )
        model = create_and_train_lstm_attention_model(
            X_train,
            y_train,
            X_val,
            y_val,
            CLASS_WEIGHTS,
            window_size=window_size,
            num_features=NUM_FEATURES,
            num_classes=NUM_CLASSES,
            epochs=epochs,
        )

        ckpt_path = os.path.join(models_dir, f"perTrial_all_out_{tag}_{fold_idx}.keras")
        model.save(ckpt_path)

        f1, eval_acc, _ = evaluate_trial_model(
            model, test_inputs, test_labels, window_size, delay
        )
        print(f"Fold {fold_idx}: Eval Accuracy: {eval_acc:.4f} - F1 Score: {f1:.4f}")
        total_eval += eval_acc

    print(f"\nAverage Mixed-Train Eval Accuracy (Mixed -> {skill_group}): {total_eval / len(folds):.4f}")


def run_eval_mixed_fold(data_dict, fold_dict, skill_group, out_fold, models_dir, window_size, delay, num_folds=4):
    """Evaluate a saved intra-class fold checkpoint across all opposite folds + held-out fold (Cell 46)."""
    tag = SHORT_TAG[skill_group]
    opposite_group = "above_median" if skill_group == "below_median" else "below_median"
    ckpt_path = os.path.join(models_dir, f"perTrial_{tag}_{out_fold}.keras")

    model = load_saved_model(ckpt_path)
    print(f"Loaded model: {ckpt_path}")

    total_eval = 0.0
    for test_ind in range(num_folds):
        _, test_seqs = get_splits_trial_fold(data_dict, fold_dict, opposite_group, test_ind)
        test_inputs, test_labels = prepare_seq_list(test_seqs)
        f1, eval_acc, _ = evaluate_trial_model(model, test_inputs, test_labels, window_size, delay)
        print(f"Opposite ({opposite_group}) fold {test_ind}: Eval Accuracy: {eval_acc:.4f} - F1: {f1:.4f}")
        total_eval += eval_acc

    _, held_out_seqs = get_splits_trial_fold(data_dict, fold_dict, skill_group, out_fold)
    held_inputs, held_labels = prepare_seq_list(held_out_seqs)
    f1, held_eval_acc, _ = evaluate_trial_model(model, held_inputs, held_labels, window_size, delay)
    print(f"Held-out ({skill_group}) fold {out_fold}: Eval Accuracy: {held_eval_acc:.4f} - F1: {f1:.4f}")
    total_eval += num_folds * held_eval_acc

    avg_eval = total_eval / (2 * num_folds)
    print(f"Fold {out_fold} Average Mixed Eval Accuracy ({skill_group} -> Mixed): {avg_eval:.4f}")
    return avg_eval


def parse_args():
    parser = argparse.ArgumentParser(description="Trial-Centric Gesture Recognition Skill Experiments")
    parser.add_argument(
        "--mode",
        choices=["intra", "inter", "mixed_train", "eval_mixed"],
        default="intra",
        help="Trial-centric experiment mode.",
    )
    parser.add_argument(
        "--skill-group",
        choices=["below_median", "above_median"],
        default="below_median",
        help="Trial skill subset (<19 below_median / Lower, >=19 above_median / Upper).",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3],
        help="Fold indices (0..3) to train or evaluate.",
    )
    parser.add_argument("--num-folds", type=int, default=4, help="Total number of CV folds (default: 4).")
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH, help="Path to standardized .pkl file.")
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help="Directory to save/load .keras models.")
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--delay", type=int, default=DELAY)
    parser.add_argument("--epochs", type=int, default=40)
    return parser.parse_args()


def main():
    args = parse_args()
    data_dict = load_dataset(args.data_path)
    fold_dict = build_trial_fold_dict(k=args.num_folds)

    if args.mode == "intra":
        run_intra_kfold(
            data_dict,
            fold_dict,
            args.skill_group,
            args.folds,
            args.models_dir,
            args.window_size,
            args.delay,
            args.epochs,
        )
    elif args.mode == "inter":
        run_inter_all(
            data_dict,
            fold_dict,
            args.skill_group,
            args.models_dir,
            args.window_size,
            args.delay,
            args.epochs,
        )
    elif args.mode == "mixed_train":
        run_mixed_train_kfold(
            data_dict,
            fold_dict,
            args.skill_group,
            args.folds,
            args.models_dir,
            args.window_size,
            args.delay,
            args.epochs,
        )
    elif args.mode == "eval_mixed":
        scores = [
            run_eval_mixed_fold(
                data_dict,
                fold_dict,
                args.skill_group,
                fold_idx,
                args.models_dir,
                args.window_size,
                args.delay,
                num_folds=args.num_folds,
            )
            for fold_idx in args.folds
        ]
        print(f"\nOverall Mean Mixed Eval Accuracy across folds {args.folds}: {sum(scores) / len(scores):.4f}")


if __name__ == "__main__":
    main()
