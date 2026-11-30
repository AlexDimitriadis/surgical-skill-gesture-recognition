"""Runner for User-Centric skill stratification experiments (Table I in CRAS 2025 paper).

Supported modes:
  - intra          : Leave-One-User-Out CV within a skill class (lower, upper, or mixed)
  - inter          : Train on all users in one skill class (lower or upper), test on the other
  - mixed_to_group : Train on Mixed (leaving 1 target user out at a time), test on lower or upper
  - eval_mixed     : Evaluate saved single-class LOOCV checkpoints against the Mixed user pool
"""

import argparse
import os

from config import (
    ALL_USERS,
    CLASS_WEIGHTS,
    DEFAULT_DATA_PATH,
    DEFAULT_MODELS_DIR,
    DEFAULT_RESULTS_DIR,
    DELAY,
    LOWER_SKILL_USERS,
    NUM_CLASSES,
    NUM_FEATURES,
    TRAIN_STEP_SIZE,
    UPPER_SKILL_USERS,
    WINDOW_SIZE,
)
from data_utils import get_splits, load_dataset, prepare_data, prepare_seq_list
from model import create_and_train_lstm_attention_model, load_saved_model
from utils import evaluate_user_model


SKILL_GROUPS = {
    "lower": LOWER_SKILL_USERS,
    "upper": UPPER_SKILL_USERS,
    "mixed": ALL_USERS,
}


def run_intra_loocv(data_dict, group_name, models_dir, results_dir, window_size, delay, epochs):
    """LOOCV within Lower, Upper, or Mixed user groups (Cell 11)."""
    target_users = SKILL_GROUPS[group_name]
    exclude_users = [u for u in ALL_USERS if u not in target_users]
    group_tag = "".join(target_users)

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(
        results_dir, f"user_intra_{group_tag}_ws_{window_size}_delay_{delay}ts.txt"
    )

    avg_calc_acc = 0.0
    avg_eval_acc = 0.0
    avg_f1 = 0.0
    overall_acc_sum = 0.0

    with open(out_path, "w", encoding="utf-8") as outfile:
        outfile.write(
            f"*** User-Centric Intra-Class LOOCV ({group_name}: {target_users}) | "
            f"window_size={window_size}, delay={delay} ***\n"
        )

        for user in target_users:
            print(f"\n=== Processing held-out user: {user} ===")
            outfile.write(f"Processing user: {user}\n")

            train_seqs, test_seqs = get_splits(data_dict, user, exclude_users)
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

            ckpt_path = os.path.join(models_dir, f"{user}_out_2RangeDiv_{group_tag}.keras")
            model.save(ckpt_path)

            total_acc, f1, eval_acc, overall_acc = evaluate_user_model(
                model, user, test_inputs, test_labels, window_size, delay
            )
            outfile.write(
                f"Eval Accuracy: {eval_acc:.4f} - Calc Accuracy: {total_acc:.2f} - F1 Score: {f1:.4f}\n"
            )

            avg_calc_acc += total_acc
            avg_eval_acc += eval_acc
            avg_f1 += float(f1)
            overall_acc_sum += overall_acc

        n_users = len(target_users)
        summary = (
            f"*********************************************\n"
            f"* Group: {group_name} ({group_tag}) | ws={window_size}, delay={delay}\n"
            f"* Mean Eval Accuracy    : {avg_eval_acc / n_users:.4f}\n"
            f"* Mean Per-Trial Acc (%): {avg_calc_acc / n_users:.2f}\n"
            f"* Mean Overall Accuracy : {overall_acc_sum / n_users:.4f}\n"
            f"* Mean F1 Score         : {avg_f1 / n_users:.4f}\n"
            f"*********************************************\n"
        )
        print(summary)
        outfile.write(summary)


def run_inter_class(data_dict, train_group, models_dir, results_dir, window_size, delay, epochs):
    """Train on all users of one class (Lower or Upper), evaluate on all users of the other (Cell 28)."""
    if train_group not in ("lower", "upper"):
        raise ValueError("Inter-class training requires --train-group lower or upper.")

    eval_group = "upper" if train_group == "lower" else "lower"
    test_users = SKILL_GROUPS[eval_group]

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # Excluding all opposite-group users from training leaves all 4 users of train_group
    train_seqs, _ = get_splits(data_dict, test_users[0], exclude_users=test_users[1:])
    train_inputs, train_labels = prepare_seq_list(train_seqs)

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

    ckpt_path = os.path.join(models_dir, f"no_user_out_2RangeDiv_{train_group}.keras")
    model.save(ckpt_path)

    out_path = os.path.join(results_dir, f"user_inter_{train_group}_to_{eval_group}.txt")
    total_eval = 0.0
    with open(out_path, "w", encoding="utf-8") as outfile:
        for user in test_users:
            _, test_seqs = get_splits(data_dict, user)
            test_inputs, test_labels = prepare_seq_list(test_seqs)
            total_acc, f1, eval_acc, _ = evaluate_user_model(
                model, user, test_inputs, test_labels, window_size, delay
            )
            line = f"{user}: Eval Accuracy: {eval_acc:.4f} - Calc Accuracy: {total_acc:.2f} - F1: {f1:.4f}\n"
            print(line.strip())
            outfile.write(line)
            total_eval += eval_acc

        mean_eval = total_eval / len(test_users)
        print(f"Average Inter-Class Eval Accuracy ({train_group} -> {eval_group}): {mean_eval:.4f}")
        outfile.write(f"Average Eval Accuracy: {mean_eval:.4f}\n")


def run_mixed_to_group(data_dict, eval_group, models_dir, results_dir, window_size, delay, epochs):
    """Train on Mixed leaving 1 target user out at a time; average across target skill class."""
    if eval_group not in ("lower", "upper"):
        raise ValueError("--eval-group must be lower or upper for mixed_to_group.")

    target_users = SKILL_GROUPS[eval_group]
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, f"user_mixed_to_{eval_group}.txt")

    total_eval = 0.0
    with open(out_path, "w", encoding="utf-8") as outfile:
        for user in target_users:
            train_seqs, test_seqs = get_splits(data_dict, user)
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
            ckpt_path = os.path.join(models_dir, f"{user}_out_Mixed.keras")
            model.save(ckpt_path)

            total_acc, f1, eval_acc, _ = evaluate_user_model(
                model, user, test_inputs, test_labels, window_size, delay
            )
            line = f"{user}: Eval Accuracy: {eval_acc:.4f} - Calc Accuracy: {total_acc:.2f} - F1: {f1:.4f}\n"
            print(line.strip())
            outfile.write(line)
            total_eval += eval_acc

        mean_eval = total_eval / len(target_users)
        print(f"Average Eval Accuracy (mixed -> {eval_group}): {mean_eval:.4f}")
        outfile.write(f"Average Eval Accuracy: {mean_eval:.4f}\n")


def run_eval_mixed_from_saved(data_dict, train_group, held_out_user, model_path, window_size, delay):
    """Evaluate a saved single-class LOOCV checkpoint on Mixed (opposite users + held-out user, Cell 29)."""
    if train_group not in ("lower", "upper"):
        raise ValueError("--train-group must be lower or upper for eval_mixed.")

    opposite_group = "upper" if train_group == "lower" else "lower"
    opposite_users = SKILL_GROUPS[opposite_group]
    test_users = opposite_users + [held_out_user]

    model = load_saved_model(model_path)
    print(f"Loaded model from {model_path}")

    total_eval = 0.0
    for user in test_users:
        _, test_seqs = get_splits(data_dict, user)
        test_inputs, test_labels = prepare_seq_list(test_seqs)
        total_acc, f1, eval_acc, _ = evaluate_user_model(
            model, user, test_inputs, test_labels, window_size, delay
        )
        print(f"{user}: Eval Accuracy: {eval_acc:.4f} - Calc Accuracy: {total_acc:.2f} - F1: {f1:.4f}")
        if user == held_out_user:
            total_eval += len(opposite_users) * eval_acc
        else:
            total_eval += eval_acc

    weighted_avg = total_eval / (2 * len(opposite_users))
    print(f"Mixed Evaluation Accuracy ({train_group} [{held_out_user} out] -> Mixed): {weighted_avg:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="User-Centric Gesture Recognition Skill Experiments")
    parser.add_argument(
        "--mode",
        choices=["intra", "inter", "mixed_to_group", "eval_mixed"],
        default="intra",
        help="Experiment validation scheme to run.",
    )
    parser.add_argument(
        "--train-group",
        choices=["lower", "upper", "mixed"],
        default="lower",
        help="Skill group used for training.",
    )
    parser.add_argument(
        "--eval-group",
        choices=["lower", "upper"],
        default="lower",
        help="Target skill group when running --mode mixed_to_group.",
    )
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH, help="Path to standardized .pkl file.")
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help="Directory to save/load .keras models.")
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, help="Directory to write text logs.")
    parser.add_argument("--model-path", default=None, help="Checkpoint path for --mode eval_mixed.")
    parser.add_argument("--held-out-user", default="I", help="Held-out training user for --mode eval_mixed.")
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--delay", type=int, default=DELAY)
    parser.add_argument("--epochs", type=int, default=40)
    return parser.parse_args()


def main():
    args = parse_args()
    data_dict = load_dataset(args.data_path)

    if args.mode == "intra":
        run_intra_loocv(
            data_dict,
            args.train_group,
            args.models_dir,
            args.results_dir,
            args.window_size,
            args.delay,
            args.epochs,
        )
    elif args.mode == "inter":
        run_inter_class(
            data_dict,
            args.train_group,
            args.models_dir,
            args.results_dir,
            args.window_size,
            args.delay,
            args.epochs,
        )
    elif args.mode == "mixed_to_group":
        run_mixed_to_group(
            data_dict,
            args.eval_group,
            args.models_dir,
            args.results_dir,
            args.window_size,
            args.delay,
            args.epochs,
        )
    elif args.mode == "eval_mixed":
        if not args.model_path:
            raise ValueError("--model-path is required when running --mode eval_mixed.")
        run_eval_mixed_from_saved(
            data_dict,
            args.train_group,
            args.held_out_user,
            args.model_path,
            args.window_size,
            args.delay,
        )


if __name__ == "__main__":
    main()
