import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    classification_report
)

from imblearn.over_sampling import SMOTE


# Settings
INPUT_FILE = "results/ecg_features.csv"
OUTPUT_EXCEL = "results/final_model_results.xlsx"
OUTPUT_CSV = "results/final_model_results.csv"
ROC_FILE = "figures/final_roc_curve.png"

RANDOM_STATE = 42


# Selected features
FEATURES = [
    "QRS_Width",
    "Beat_Std",
    "Post_RR",
    "Beat_Min",
    "Pre_RR"
]


def main():

    print("MIT-BIH FINAL MODEL")

    # Load and clean data
    df = pd.read_csv(INPUT_FILE)

    df = df.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    print("Dataset shape:", df.shape)
    print("Selected features:", ", ".join(FEATURES))

    # Features, target and record groups
    X = df[FEATURES].copy()

    y = (df["Class"] == "Arrhythmia").astype(int)

    groups = df["Record"]

    # Record-wise train/test split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()

    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    groups_train = groups.iloc[train_idx]
    groups_test = groups.iloc[test_idx]

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print(
        "Training records:",
        sorted(groups_train.unique())
    )

    print(
        "Testing records:",
        sorted(groups_test.unique())
    )

    print("\nTraining class distribution BEFORE SMOTE:")
    print(y_train.value_counts())

    print("\nTesting class distribution:")
    print(y_test.value_counts())

    # Apply SMOTE only to training data
    print("\nApplying SMOTE...")

    smote = SMOTE(
        random_state=RANDOM_STATE
    )

    X_train_smote, y_train_smote = smote.fit_resample(
        X_train,
        y_train
    )

    print(
        "Training samples before SMOTE:",
        len(X_train)
    )

    print(
        "Training samples after SMOTE:",
        len(X_train_smote)
    )

    print("Class distribution after SMOTE:")

    print(
        pd.Series(y_train_smote).value_counts()
    )

    # Train final Random Forest
    print("\nTraining final Random Forest...")

    model = RandomForestClassifier(
        n_estimators=500,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight=None
    )

    model.fit(
        X_train_smote,
        y_train_smote
    )

    print("Random Forest training finished.")

    # Prediction
    y_pred = model.predict(X_test)

    y_probability = model.predict_proba(X_test)[:, 1]

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # Evaluation metrics
    accuracy = accuracy_score(
        y_test, y_pred
    ) * 100

    sensitivity = recall_score(
        y_test,
        y_pred,
        zero_division=0
    ) * 100

    specificity = (
        tn / (tn + fp) * 100
        if tn + fp > 0 else 0
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    ) * 100

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    ) * 100

    roc_auc = roc_auc_score(
        y_test,
        y_probability
    ) * 100

    # Print final results
    print("\nFINAL MODEL RESULTS")

    print("Confusion Matrix:\n", cm)

    print(
        f"TN: {tn} | FP: {fp} | "
        f"FN: {fn} | TP: {tp}"
    )

    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Sensitivity: {sensitivity:.2f}%")
    print(f"Specificity: {specificity:.2f}%")
    print(f"Precision: {precision:.2f}%")
    print(f"F1-Score: {f1:.2f}%")
    print(f"ROC-AUC: {roc_auc:.2f}%")

    # Classification report
    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Normal", "Arrhythmia"],
            zero_division=0
        )
    )

    # Create output directories
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # ROC curve
    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_probability
    )

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr,
        tpr,
        label="Random Forest"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Final Random Forest")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        ROC_FILE,
        dpi=300
    )

    plt.close()

    print("\nROC curve saved:", ROC_FILE)

    # Feature importance
    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_,
        "Importance_Percent":
            model.feature_importances_ * 100
    }).sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)

    importance_df["Importance_Percent"] = (
        importance_df["Importance_Percent"].round(2)
    )

    # Final results table
    results_df = pd.DataFrame({
        "Model": ["Random Forest"],
        "Features": [", ".join(FEATURES)],
        "Accuracy": [accuracy],
        "Sensitivity": [sensitivity],
        "Specificity": [specificity],
        "Precision": [precision],
        "F1-Score": [f1],
        "ROC-AUC": [roc_auc],
        "TN": [tn],
        "FP": [fp],
        "FN": [fn],
        "TP": [tp]
    })

    # Save CSV
    results_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("CSV saved:", OUTPUT_CSV)

    # Save Excel
    with pd.ExcelWriter(
        OUTPUT_EXCEL,
        engine="openpyxl"
    ) as writer:

        results_df.to_excel(
            writer,
            sheet_name="Final_Results",
            index=False
        )

        importance_df.to_excel(
            writer,
            sheet_name="Feature_Importance",
            index=False
        )

        pd.DataFrame(
            cm,
            index=[
                "Actual Normal",
                "Actual Arrhythmia"
            ],
            columns=[
                "Predicted Normal",
                "Predicted Arrhythmia"
            ]
        ).to_excel(
            writer,
            sheet_name="Confusion_Matrix"
        )

    print("Excel saved:", OUTPUT_EXCEL)

    print("\nFINAL MODEL FINISHED")


if __name__ == "__main__":
    main()
