import shap
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle


def run_shap_analysis(data_path, model_path, output_fig_path):
    """
    SHAP interpretation pipeline for trained tree-based model.
    """

    # =========================
    # Plot configuration
    # =========================
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams['mathtext.fontset'] = 'custom'
    plt.rcParams['mathtext.rm'] = 'Times New Roman'
    plt.rcParams['mathtext.it'] = 'Times New Roman:italic'

    # =========================
    # Load dataset
    # =========================
    df = pd.read_csv(data_path)

    # Generic feature set (replace original clinical names)
    feature_columns = [
        "feature_img_2ch_1", "feature_img_2ch_2",
        "feature_img_4ch_1", "feature_img_4ch_2",
        "feature_img_3ch_1", "feature_img_3ch_2",
        "feature_shape_1", "feature_shape_2", "feature_shape_3",
        "feature_hemo_1", "feature_hemo_2",
        "feature_geo_1", "feature_geo_2",
        "feature_volume_1", "feature_volume_2",
        "feature_flow_1", "feature_flow_2",
        "feature_vascular_1", "feature_vascular_2",
        "feature_velocity_1", "feature_velocity_2",
        "feature_clinical_1", "feature_clinical_2",
        "feature_clinical_3", "feature_clinical_4",
        "feature_lab_1", "feature_lab_2", "feature_lab_3"
    ]

    # Remove ID column if exists
    if "eid" in df.columns:
        df = df.drop(columns=["eid"])

    # Shuffle dataset
    df = shuffle(df, random_state=10)

    # Target variable
    y = df["vhd"]
    X = df[feature_columns]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,
        stratify=y,
        random_state=42
    )

    # =========================
    # Load trained model
    # =========================
    with open(model_path, "rb") as f:
        loaded_model = pickle.load(f)

    model = loaded_model.best_estimator_

    # =========================
    # Feature display mapping
    # =========================
    display_names = {col: col.replace("_", " ").title() for col in feature_columns}

    # =========================
    # SHAP computation
    # =========================
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    print("SHAP shape:", np.array(shap_values).shape)

    # Binary classification handling
    shap_pos = shap_values[:, :, 1] if len(np.array(shap_values).shape) == 3 else shap_values

    # Convert to DataFrame
    shap_df = pd.DataFrame(
        shap_pos,
        index=X_test.index,
        columns=X_test.columns
    )

    # Rename features for visualization
    X_test_named = X_test.rename(columns=display_names)
    shap_df_named = shap_df.rename(columns=display_names)

    # =========================
    # SHAP summary plot
    # =========================
    shap.summary_plot(
        shap_df_named.values,
        X_test_named,
        feature_names=X_test_named.columns,
        show=False
    )

    # Colorbar formatting
    colorbar_ax = plt.gcf().axes[-1]
    colorbar_ax.set_ylabel("Feature Value", fontsize=18)
    colorbar_ax.tick_params(labelsize=14)

    # Axis labels
    plt.xlabel("SHAP Value", fontsize=18)
    plt.ylabel("Features", fontsize=18)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    plt.tight_layout()
    plt.savefig(output_fig_path, format="svg", bbox_inches="tight", pad_inches=0)
    plt.show()


def main():
    """
    Main execution entry.
    """

    # =========================
    # Configurable paths
    # =========================
    data_path = "data/your_dataset.csv"
    model_path = "result/your_model.pkl"
    output_fig_path = "result/shap_summary.svg"

    run_shap_analysis(data_path, model_path, output_fig_path)


if __name__ == "__main__":
    main()