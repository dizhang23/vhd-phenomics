import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import math

from scipy.stats import ttest_ind, mannwhitneyu
from statsmodels.stats.multitest import multipletests
import matplotlib as mpl


# =========================
# Global plotting settings
# =========================
mpl.rcParams['font.family'] = 'Times New Roman'
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Times New Roman'
mpl.rcParams['mathtext.it'] = 'Times New Roman:italic'
mpl.rcParams['mathtext.bf'] = 'Times New Roman:bold'


# =========================
# Utility function
# =========================
def quartile_filter(series):
    """Remove outliers using IQR filtering."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    return series[(series >= lower) & (series <= upper)]


# =========================
# Main function
# =========================
def main():

    # =========================
    # File paths (edit here only)
    # =========================
    DATA_PATH = "./data/input_dataset.csv"
    OUTPUT_PATH = "./result/gender_distribution.svg"

    # =========================
    # Load dataset
    # =========================
    df = pd.read_csv(DATA_PATH)

    # =========================
    # Feature list (generic naming)
    # =========================
    feature_list = [
        "feature_1", "feature_2", "feature_3", "feature_4",
        "feature_5", "feature_6", "feature_7", "feature_8",
        "feature_9", "feature_10", "feature_11", "feature_12",
        "feature_13", "feature_14", "feature_15",
        "feature_16", "feature_17", "feature_18", "feature_19",
        "feature_20", "feature_21", "feature_22", "feature_23",
        "feature_24", "feature_25"
    ]

    # =========================
    # Data preprocessing
    # =========================
    for col in feature_list:
        df[col] = quartile_filter(df[col])

        # Normalize by body surface area if available
        df[col] = df.apply(
            lambda row: row[col] / row["BSA"] if not pd.isna(row.get("BSA", np.nan)) else np.nan,
            axis=1
        )

    # =========================
    # Split by group (e.g., gender)
    # =========================
    group_A = df[df["Gender"] == 1]
    group_B = df[df["Gender"] == 0]

    # =========================
    # Statistical testing
    # =========================
    p_values = []
    col_names = []
    p_map = {}

    for col in feature_list:

        groupA_data = group_A[col].dropna()
        groupB_data = group_B[col].dropna()

        try:
            # Non-parametric test for skewed variables
            if col in ["feature_16", "feature_17"]:
                stat, p_val = mannwhitneyu(groupA_data, groupB_data, alternative="two-sided")
            else:
                _, p_val = ttest_ind(
                    groupA_data,
                    groupB_data,
                    equal_var=False,
                    nan_policy="omit"
                )

            if np.isfinite(p_val):
                p_values.append(p_val)
                col_names.append(col)
                p_map[col] = p_val

        except Exception as e:
            print(f"[Warning] Failed on {col}: {e}")
            p_map[col] = np.nan

    # =========================
    # Multiple testing correction (FDR-BH)
    # =========================
    reject, q_values, _, _ = multipletests(p_values, alpha=0.05, method="fdr_bh")
    q_map = dict(zip(col_names, q_values))

    # =========================
    # Plot settings
    # =========================
    num_cols = 5
    num_rows = math.ceil(len(feature_list) / num_cols)

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(30, 2.5 * num_rows))

    # =========================
    # Feature display mapping
    # =========================
    display_names = {
        "feature_1": "Feature 1",
        "feature_2": "Feature 2",
        "feature_3": "Feature 3",
        "feature_4": "Feature 4",
    }

    # =========================
    # Visualization loop
    # =========================
    for i, col in enumerate(feature_list):

        r = i // num_cols
        c = i % num_cols

        A = group_A[col].dropna()
        B = group_B[col].dropna()

        sns.histplot(A, ax=axes[r][c], label="Group A",
                     kde=True, stat="density", color="lightblue")

        sns.histplot(B, ax=axes[r][c], label="Group B",
                     kde=True, stat="density", color="pink")

        # Mean markers
        mean_A = A.mean()
        mean_B = B.mean()

        axes[r][c].axvline(mean_A, linestyle="--", color="blue")
        axes[r][c].axvline(mean_B, linestyle="--", color="red")

        axes[r][c].text(mean_A, axes[r][c].get_ylim()[1] * 0.85,
                        f"{mean_A:.2f}", color="blue")

        axes[r][c].text(mean_B, axes[r][c].get_ylim()[1] * 0.75,
                        f"{mean_B:.2f}", color="red")

        # =========================
        # q-value annotation
        # =========================
        if col in q_map:
            q = q_map[col]

            if q < 1e-3:
                exp = int(np.floor(np.log10(q)))
                mantissa = q / 10**exp
                q_text = rf"$p = {mantissa:.2f} \times 10^{{{exp}}}$"
            else:
                q_text = rf"$p = {q:.3f}$"
        else:
            q_text = "n/a"

        axes[r][c].text(
            0.95, 0.4, q_text,
            transform=axes[r][c].transAxes,
            ha="right",
            fontsize=14
        )

        # =========================
        # Units (genericized)
        # =========================
        unit = "unit"

        axes[r][c].set_xlabel(f"{display_names.get(col, col)} ({unit})", fontsize=14)
        axes[r][c].set_ylabel("Density", fontsize=14)

        axes[r][c].tick_params(axis="both", labelsize=12)

    # =========================
    # Legend (single global)
    # =========================
    axes[-1][-1].legend(fontsize=12, framealpha=0.5)

    # =========================
    # Save figure
    # =========================
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, format="svg", bbox_inches="tight", pad_inches=0.6)
    plt.show()


# =========================
# Entry point
# =========================
if __name__ == "__main__":
    main()