import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve

from matplotlib import rcParams

# =========================
# Global plotting settings
# =========================
rcParams['font.family'] = 'Times New Roman'
rcParams['mathtext.fontset'] = 'custom'
rcParams['mathtext.rm'] = 'Times New Roman'
rcParams['mathtext.it'] = 'Times New Roman:italic'
rcParams['mathtext.bf'] = 'Times New Roman:bold'


# =========================
# Utility function
# =========================
def find_optimal_cutoff_youden(df, event_col, risk_score_col):
    """Compute optimal cutoff using Youden's index from ROC curve."""
    fpr, tpr, thresholds = roc_curve(df[event_col], df[risk_score_col])
    youden_index = tpr - fpr
    best_idx = np.argmax(youden_index)
    return thresholds[best_idx], youden_index[best_idx]


# =========================
# Main pipeline
# =========================
def main():

    # =========================
    # Config (replace paths here only)
    # =========================
    MAIN_DATA_PATH = "./data/survival_dataset.csv"
    OUTPUT_DIR = "./result/"

    EVENT_COL = "event"
    TIME_COL = "time"

    # =========================
    # Feature set (generic naming)
    # =========================
    feature_groups = {
        "All_features": [
            "feature_1", "feature_2", "feature_3", "feature_4",
            "feature_5", "feature_6", "feature_7", "feature_8",
            "feature_9", "feature_10", "feature_11", "feature_12",
            "feature_13", "feature_14", "feature_15",
            "feature_16", "feature_17", "feature_18", "feature_19",
            "feature_20", "feature_21", "feature_22", "feature_23",
            "feature_24", "feature_25",
            "clinical_1", "clinical_2", "clinical_3", "clinical_4",
            "clinical_5", "clinical_6", "clinical_7", "clinical_8",
            "clinical_9", "clinical_10", "clinical_11"
        ]
    }

    # =========================
    # Load data
    # =========================
    df = pd.read_csv(MAIN_DATA_PATH)
    df.columns = df.columns.str.replace(" ", "_")

    # Standardize continuous variables
    continuous_vars = feature_groups["All_features"]
    df[continuous_vars] = StandardScaler().fit_transform(df[continuous_vars])

    # =========================
    # Loop over feature groups
    # =========================
    for group_name, features in feature_groups.items():

        df_group = df.dropna(subset=features + [TIME_COL, EVENT_COL]).copy()

        if df_group.empty:
            print(f"[Skip] No valid data for group: {group_name}")
            continue

        try:
            # =========================
            # Cox model fitting
            # =========================
            cph = CoxPHFitter(penalizer=0.1)
            cph.fit(df_group, duration_col=TIME_COL, event_col=EVENT_COL,
                    formula=" + ".join(features))

            significant_vars = cph.summary[cph.summary["p"] < 0.05]
            print("Significant variables:", significant_vars.index.tolist())

            # =========================
            # Risk score
            # =========================
            risk_scores = np.log(cph.predict_partial_hazard(df_group))
            df_group["risk_score"] = risk_scores

            # =========================
            # Optimal cutoff
            # =========================
            optimal_cutoff, youden = find_optimal_cutoff_youden(
                df_group, EVENT_COL, "risk_score"
            )
            print(f"Optimal cutoff: {optimal_cutoff:.4f}, Youden: {youden:.4f}")

            # Risk groups
            df_group["risk_group"] = (df_group["risk_score"] > optimal_cutoff).astype(int)

            # =========================
            # HR estimation model
            # =========================
            cph_hr = CoxPHFitter()
            cph_hr.fit(df_group,
                       duration_col=TIME_COL,
                       event_col=EVENT_COL,
                       formula="risk_group + clinical_1 + clinical_2")

            hr = cph_hr.summary.loc["risk_group", "exp(coef)"]
            hr_l = cph_hr.summary.loc["risk_group", "exp(coef) lower 95%"]
            hr_u = cph_hr.summary.loc["risk_group", "exp(coef) upper 95%"]
            p_value = cph_hr.summary.loc["risk_group", "p"]

            print(f"HR = {hr:.2f} ({hr_l:.2f}-{hr_u:.2f}), p={p_value:.2e}")

            # =========================
            # Kaplan-Meier curves
            # =========================
            fig, ax = plt.subplots(figsize=(8, 8))
            plt.subplots_adjust(bottom=0.25)

            kmf_high = KaplanMeierFitter()
            kmf_low = KaplanMeierFitter()

            high_mask = df_group["risk_group"] == 1
            low_mask = df_group["risk_group"] == 0

            kmf_high.fit(df_group[high_mask][TIME_COL],
                         df_group[high_mask][EVENT_COL],
                         label="High-risk group")

            kmf_low.fit(df_group[low_mask][TIME_COL],
                        df_group[low_mask][EVENT_COL],
                        label="Low-risk group")

            kmf_high.plot_survival_function(ax=ax, ci_show=True, color="red")
            kmf_low.plot_survival_function(ax=ax, ci_show=True, color="blue")

            add_at_risk_counts(
                kmf_high, kmf_low,
                ax=ax,
                rows_to_show=["At risk", "Events"],
                ypos=-0.5,
                fontsize=16
            )

            ax.set_xlabel("Time (years)", fontsize=18)
            ax.set_ylabel("Survival probability", fontsize=18)

            # HR annotation
            ax.text(
                0.05, 0.35,
                f"HR = {hr:.2f} ({hr_l:.2f}-{hr_u:.2f})\n"
                f"p = {p_value:.2e}",
                transform=ax.transAxes,
                fontsize=14
            )

            # =========================
            # Statistics
            # =========================
            logrank = logrank_test(
                df_group[high_mask][TIME_COL],
                df_group[low_mask][TIME_COL],
                df_group[high_mask][EVENT_COL],
                df_group[low_mask][EVENT_COL]
            )

            c_index = concordance_index(
                df_group[TIME_COL],
                -df_group["risk_score"],
                df_group[EVENT_COL]
            )

            print(f"Log-rank p = {logrank.p_value:.4f}")
            print(f"C-index = {c_index:.4f}")

            # =========================
            # Save figure
            # =========================
            plt.tight_layout()
            plt.savefig(f"{OUTPUT_DIR}KM_{group_name}.svg", format="svg")
            plt.show()

        except Exception as e:
            print(f"[Error] Group {group_name}: {str(e)}")


# =========================
# Entry point
# =========================
if __name__ == "__main__":
    main()