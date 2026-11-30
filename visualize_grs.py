"""Standalone visualization script for GRS distributions and experimental results (Fig. 2 & exploratory plots)."""

import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns

from config import JIGSAWS_SUTURING_GRS_DATA


def _parse_short_trials(raw_data=JIGSAWS_SUTURING_GRS_DATA):
    """Parse trial labels (e.g. B01..I05), GRS scores, and per-user score lists."""
    arguments = []
    values = []
    categories = {}

    for line in raw_data.strip().split("\n"):
        parts = line.split()
        raw_trial = parts[0].replace("Suturing_", "")
        # Format B001 -> B01 for compact x-axis labels
        short_arg = f"{raw_trial[0]}{int(raw_trial[1:]):02d}"
        val = int(parts[2])
        user = short_arg[0]

        arguments.append(short_arg)
        values.append(val)
        categories.setdefault(user, []).append((short_arg, val))

    return arguments, values, categories


def _finalize_plot(save_dir, filename, show):
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        out_file = os.path.join(save_dir, filename)
        plt.savefig(out_file, dpi=300, bbox_inches="tight")
        print(f"Saved figure: {out_file}")
    if show:
        plt.show()
    else:
        plt.close()


def plot_fig2_up_user_grs(save_dir=None, show=True):
    """Paper Fig. 2 (UP): Average GRS per user divided into Lower vs. Upper skill at median 18.8."""
    _, _, categories = _parse_short_trials()
    users = sorted(categories.keys())
    avg_scores = [float(np.mean([v for _, v in categories[u]])) for u in users]
    overall_mean = float(np.mean(avg_scores))

    plt.figure(figsize=(12, 6))
    colors = ["#FF9999" if score < overall_mean else "#66B2FF" for score in avg_scores]
    bars = plt.bar(users, avg_scores, color=colors, alpha=0.7)
    plt.axhline(y=18.8, color="red", linestyle="--", label="Median (18.8)")

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=12,
        )

    plt.xlabel("User", fontsize=16)
    plt.ylabel("Average Score", fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=14)

    _finalize_plot(save_dir, "fig2_up_user_grs.png", show)


def plot_fig2_down_trial_grs(save_dir=None, show=True):
    """Paper Fig. 2 (DOWN): Individual trials sorted by GRS value and split at median 19.00."""
    arguments, values, _ = _parse_short_trials()
    paired = sorted(zip(arguments, values), key=lambda x: x[1])
    sorted_args = [x[0] for x in paired]
    sorted_vals = [x[1] for x in paired]
    median_value = float(np.median(sorted_vals))

    plt.figure(figsize=(12, 6))
    plt.scatter(
        [a for a, v in paired if v < median_value],
        [v for _, v in paired if v < median_value],
        marker="o",
        c="r",
        label="Trials Below Median",
    )
    plt.scatter(
        [a for a, v in paired if v >= median_value],
        [v for _, v in paired if v >= median_value],
        marker="o",
        c="b",
        label="Trials Above Median",
    )
    plt.axhline(
        y=median_value,
        color="g",
        linestyle="--",
        label=f"Median Value: {median_value:.2f}",
    )

    plt.xlabel("Trial", fontsize=14)
    plt.ylabel("GRS Value", fontsize=14)
    plt.xticks(rotation=45, fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True)
    plt.legend(fontsize=12)
    plt.ylim(bottom=0)

    _finalize_plot(save_dir, "fig2_down_trial_grs.png", show)


def plot_trials_grouped_by_user(save_dir=None, show=True):
    """GRS per trial grouped by user with shaded user regions and user average markers."""
    arguments, values, categories = _parse_short_trials()
    median_value = 19.0

    plt.figure(figsize=(12, 6))
    plt.scatter(arguments, values, marker="o", color="b", label="Individual Values")

    band_colors = ["#f0f8ff", "#e6e6fa", "#ffe4e1", "#f5f5dc", "#dcdcdc", "#fafad2"]
    first = True
    for i, (_, items) in enumerate(categories.items()):
        plt.axvspan(items[0][0], items[-1][0], color=band_colors[i % len(band_colors)], alpha=0.5)
        avg_val = float(np.mean([item[1] for item in items]))
        mid_arg = items[len(items) // 2][0]
        plt.scatter(
            mid_arg,
            avg_val,
            marker="D",
            color="r",
            label="User average score" if first else "",
        )
        first = False

    plt.axhline(
        y=median_value,
        color="g",
        linestyle="--",
        label=f"Median Value: {median_value:.2f}",
        linewidth=2,
    )
    plt.xlabel("Trial", fontsize=14)
    plt.ylabel("Value", fontsize=14)
    plt.xticks(rotation=60, fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True)
    plt.legend(fontsize=12)
    plt.ylim(bottom=0)

    _finalize_plot(save_dir, "trials_grouped_by_user.png", show)


def plot_grs_gaussian_and_3range(save_dir=None, show=True):
    """Gaussian bell curve fit of trial GRS scores and exploratory 3-range user division."""
    _, trial_scores, categories = _parse_short_trials()
    mean = float(np.mean(trial_scores))
    std_dev = float(np.std(trial_scores))
    x_vals = np.linspace(min(trial_scores), max(trial_scores), 100)
    y_vals = stats.norm.pdf(x_vals, mean, std_dev)

    plt.figure(figsize=(10, 5))
    plt.hist(trial_scores, bins=10, density=True, alpha=0.6, color="blue", label="Trial Score Distribution")
    plt.plot(x_vals, y_vals, "r-", label="Gaussian Fit")
    plt.xlabel("Trial Scores")
    plt.ylabel("Density")
    plt.title("Gaussian Bell Curve Fit of Trial Scores")
    plt.legend()
    plt.grid(True)
    _finalize_plot(save_dir, "grs_gaussian_fit.png", show)

    users = sorted(categories.keys())
    avg_scores = [float(np.mean([v for _, v in categories[u]])) for u in users]
    overall_mean = float(np.mean(avg_scores))
    overall_std = float(np.std(avg_scores))
    lower_thr = overall_mean - 0.5 * overall_std
    upper_thr = overall_mean + 0.5 * overall_std

    colors = [
        "#FF9999" if s < lower_thr else ("#99FF99" if s > upper_thr else "#9999FF")
        for s in avg_scores
    ]
    plt.figure(figsize=(12, 6))
    bars = plt.bar(users, avg_scores, color=colors, alpha=0.7)
    plt.axhline(y=overall_mean, color="black", linestyle="--", label=f"Mean ({overall_mean:.2f})")
    plt.axhline(y=lower_thr, color="red", linestyle=":", label=f"Lower Threshold ({lower_thr:.2f})")
    plt.axhline(y=upper_thr, color="green", linestyle=":", label=f"Upper Threshold ({upper_thr:.2f})")
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, h, f"{h:.2f}", ha="center", va="bottom")
    plt.xlabel("User")
    plt.ylabel("Average Score")
    plt.title("Averages with Three-Range Division")
    plt.grid(True, alpha=0.3)
    plt.legend()
    _finalize_plot(save_dir, "user_grs_3range.png", show)


def plot_accuracy_vs_grs(save_dir=None, show=True):
    """Dual-axis plot comparing per-user LOOCV accuracy and mean GRS score."""
    data = [
        {"Character": "B", "Accuracy": 81.47, "GRS": 13.20},
        {"Character": "C", "Accuracy": 85.73, "GRS": 23.80},
        {"Character": "D", "Accuracy": 70.86, "GRS": 13.80},
        {"Character": "E", "Accuracy": 84.58, "GRS": 18.80},
        {"Character": "F", "Accuracy": 86.70, "GRS": 26.40},
        {"Character": "G", "Accuracy": 76.68, "GRS": 17.60},
        {"Character": "H", "Accuracy": 82.04, "GRS": 19.75},
        {"Character": "I", "Accuracy": 83.83, "GRS": 19.80},
    ]
    df = pd.DataFrame(data)

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.set_xlabel("User")
    ax1.set_ylabel("Accuracy (%)", color="tab:red")
    ax1.plot(df["Character"], df["Accuracy"], marker="o", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    ax1.set_ylim(bottom=0)
    ax1.grid(True, axis="y", linestyle="--")

    ax2 = ax1.twinx()
    ax2.set_ylabel("GRS", color="tab:blue")
    ax2.plot(df["Character"], df["GRS"], marker="s", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax2.set_ylim(bottom=0)

    plt.title("Accuracy and GRS by User")
    fig.tight_layout()
    _finalize_plot(save_dir, "accuracy_vs_grs.png", show)


def plot_tables_heatmaps(save_dir=None, show=True):
    """Plot Table I (User-centric) and Table II (Trial-centric) accuracy heatmaps."""
    table1 = pd.DataFrame(
        {
            "Lower": [69.44, 71.57, 78.39],
            "Upper": [81.12, 83.86, 84.50],
            "Mixed": [74.67, 77.61, 81.50],
        },
        index=["Lower", "Upper", "Mixed"],
    )
    table2 = pd.DataFrame(
        {
            "Lower": [76.06, 75.32, 78.32],
            "Upper": [86.10, 88.15, 88.55],
            "Mixed": [79.80, 80.96, 83.43],
        },
        index=["Lower", "Upper", "Mixed"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(table1, annot=True, cmap="YlGnBu", fmt=".2f", ax=axes[0])
    axes[0].set_title("Table I: User-Centric Accuracy (%)")
    axes[0].set_xlabel("Test")
    axes[0].set_ylabel("Train")

    sns.heatmap(table2, annot=True, cmap="YlGnBu", fmt=".2f", ax=axes[1])
    axes[1].set_title("Table II: Trial-Centric Accuracy (%)")
    axes[1].set_xlabel("Test")
    axes[1].set_ylabel("Train")

    fig.tight_layout()
    _finalize_plot(save_dir, "results_heatmaps.png", show)


def main():
    parser = argparse.ArgumentParser(description="Generate GRS and CRAS 2025 paper plots.")
    parser.add_argument(
        "--plot",
        choices=["all", "fig2", "grouped", "gaussian", "acc_grs", "heatmaps"],
        default="fig2",
        help="Which figure(s) to generate.",
    )
    parser.add_argument("--save-dir", default=None, help="Optional folder to save PNG figures.")
    parser.add_argument("--no-show", action="store_true", help="Do not open interactive matplotlib windows.")
    args = parser.parse_args()

    show = not args.no_show
    if args.plot in ("all", "fig2"):
        plot_fig2_up_user_grs(args.save_dir, show)
        plot_fig2_down_trial_grs(args.save_dir, show)
    if args.plot in ("all", "grouped"):
        plot_trials_grouped_by_user(args.save_dir, show)
    if args.plot in ("all", "gaussian"):
        plot_grs_gaussian_and_3range(args.save_dir, show)
    if args.plot in ("all", "acc_grs"):
        plot_accuracy_vs_grs(args.save_dir, show)
    if args.plot in ("all", "heatmaps"):
        plot_tables_heatmaps(args.save_dir, show)


if __name__ == "__main__":
    main()
