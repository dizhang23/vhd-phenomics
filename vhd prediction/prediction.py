import os
import pickle
import numpy as np
import pandas as pd

from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split, RepeatedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_recall_curve,
    confusion_matrix
)
from sklearn.cluster import KMeans


# =========================
# Feature definition (generalized)
# =========================
FEATURE_COLUMNS = [
    # imaging-derived geometric features
    'feature_set_1', 'feature_set_2', 'feature_set_3', 'feature_set_4',

    # shape descriptors
    'shape_metric_1', 'shape_metric_2', 'shape_metric_3',

    # functional flow features
    'flow_metric_1', 'flow_metric_2', 'flow_metric_3',

    # vessel geometry
    'geometry_metric_1', 'geometry_metric_2', 'geometry_metric_3',

    # intensity / derived biomarkers
    'biomarker_1', 'biomarker_2', 'biomarker_3',

    # extended imaging phenotypes
    'extended_feature_1', 'extended_feature_2', 'extended_feature_3',
    'extended_feature_4', 'extended_feature_5', 'extended_feature_6',
    'extended_feature_7', 'extended_feature_8', 'extended_feature_9',
    'extended_feature_10', 'extended_feature_11'
]


# =========================
# Core sampling strategy
# =========================
def kmeans_undersample(X_train, y_train, K=3, ratio=1.0, random_state=10):
    """
    KMeans-based undersampling for majority class.
    """

    train_df = X_train.copy()
    train_df["label"] = y_train.values

    majority = train_df[train_df["label"] == 0].drop(columns=["label"])
    minority = train_df[train_df["label"] == 1]

    # clustering on majority class only
    kmeans = KMeans(n_clusters=K, random_state=random_state)
    cluster_labels = kmeans.fit_predict(majority)

    majority["cluster"] = cluster_labels

    counts = pd.Series(cluster_labels).value_counts(normalize=True)

    target_sizes = (counts * len(minority) * ratio).round().astype(int)

    sampled = []

    for c, n in target_sizes.items():
        cluster_data = majority[majority["cluster"] == c]
        sampled.append(cluster_data.sample(n=n, replace=False, random_state=0))

    sampled_majority = pd.concat(sampled).drop(columns=["cluster"])
    sampled_majority["label"] = 0

    final = pd.concat([sampled_majority, minority], axis=0)
    final = shuffle(final, random_state=0)

    return final.drop(columns=["label"]), final["label"]


# =========================
# Main pipeline
# =========================
def main(
    data_path,
    model_output_path,
    id_column="eid",
    target_column="vhd",
    test_size=0.3,
    k_clusters=3,
    random_state=42
):

    # -------------------------
    # Load dataset
    # -------------------------
    df = pd.read_csv(data_path)

    df = df.drop(columns=[id_column])
    df = shuffle(df, random_state=10)

    y = df[target_column]
    X = df[FEATURE_COLUMNS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )

    print(f"Training positives: {y_train.value_counts()[1]}")

    # -------------------------
    # KMeans undersampling
    # -------------------------
    X_train_balanced, y_train_balanced = kmeans_undersample(
        X_train, y_train,
        K=k_clusters,
        ratio=1.0
    )

    # -------------------------
    # Model training
    # -------------------------
    param_grid = {"n_estimators": [200]}

    cv = RepeatedKFold(n_splits=10, n_repeats=10, random_state=42)

    rf_model = RandomForestClassifier(
        class_weight="balanced",
        max_features="sqrt",
        random_state=10
    )
    
    # gbdt_model = GradientBoostingClassifier(
    #     learning_rate=0.01,
    #     n_estimators=140,
    #     max_depth=5,
    #     subsample=0.8,
    #     loss='log_loss',
    #     random_state=random_state
    # )
    #
    # xgb_model = XGBClassifier(
    #     n_estimators=300,
    #     learning_rate=0.05,
    #     max_depth=5,
    #     subsample=0.8,
    #     colsample_bytree=0.8,
    #     reg_lambda=1.0,
    #     reg_alpha=0,
    #     objective='binary:logistic',
    #     eval_metric='auc',
    #     random_state=10,
    #     n_jobs=-1
    # )
    #
    # svm_model = SVC(
    #     kernel='rbf',
    #     C=1.0,
    #     gamma='scale',
    #     probability=True,
    #     class_weight='balanced',
    #     random_state=10
    # )
    #
    # mlp_model = MLPClassifier(
    #     hidden_layer_sizes=(128, 64),
    #     activation='relu',
    #     solver='adam',
    #     alpha=1e-4,
    #     batch_size=64,
    #     learning_rate_init=1e-3,
    #     max_iter=300,
    #     random_state=10
    # )

    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True
    )

    grid.fit(X_train_balanced, y_train_balanced)

    print("Best params:", grid.best_params_)
    print("Best CV score:", grid.best_score_)

    # save model
    with open(model_output_path, "wb") as f:
        pickle.dump(grid, f)

    # -------------------------
    # Evaluation
    # -------------------------
    with open(model_output_path, "rb") as f:
        model = pickle.load(f)

    y_proba = model.predict_proba(X_test)[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    best_idx = np.argmax(f1)

    best_threshold = thresholds[max(best_idx - 1, 0)]
    y_pred = (y_proba >= best_threshold).astype(int)

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print("\n===== Evaluation =====")
    print(f"Best threshold: {best_threshold:.3f}")
    print(f"Accuracy: {acc:.3f}")
    print(f"F1: {f1[best_idx]:.3f}")
    print(f"Precision: {precision[best_idx]:.3f}")
    print(f"Recall: {recall[best_idx]:.3f}")
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print(f"AUC: {auc:.3f}")


# =========================
# Entry point
# =========================
if __name__ == "__main__":

    DATA_PATH = "data/your_dataset.csv"
    MODEL_PATH = "result/rf_model.pkl"

    main(
        data_path=DATA_PATH,
        model_output_path=MODEL_PATH
    )