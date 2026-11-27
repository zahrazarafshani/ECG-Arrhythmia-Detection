import os
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE


# Settings
INPUT_FILE = "results/ecg_features.csv"
OUTPUT_CSV = "results/feature_selection_results.csv"
OUTPUT_EXCEL = "results/feature_selection_results.xlsx"

RANDOM_STATE = 42
N_SPLITS = 5


# Feature sets
ALL_FEATURES = [
    "Pre_RR",
    "Post_RR",
    "RR_Ratio",
    "Beat_Mean",
    "Beat_Std",
    "Beat_Min",
    "Beat_Max",
    "Peak_to_Peak",
    "Energy",
    "RMS",
    "QRS_Width"
]

TOP_5 = [
    "QRS_Width",
    "Beat_Std",
    "Post_RR",
    "Beat_Min",
    "Pre_RR"
]

TOP_3 = [
    "QRS_Width",
    "Beat_Std",
    "Post_RR"
]


# Evaluate each feature set
def evaluate_feature_set(
    df,
    y,
    groups,
    cv,
    feature_list,
    feature_set_name
):

    print(
        f"\nFeature Set: {feature_set_name} "
        f"({len(feature_list)} features)"
    )

    print("Features:", ", ".join(feature_list))

    X = df[feature_list].copy()

    fold_results = []

    for fold_number, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups),
        start=1
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Apply SMOTE only to training data
        smote = SMOTE(
            random_state=RANDOM_STATE
        )

        X_train_smote, y_train_smote = smote.fit_resample(
            X_train,
            y_train
        )

        print(
            f"Fold {fold_number}: "
            f"Train={len(X_train)}, "
            f"SMOTE={len(X_train_smote)}, "
            f"Test={len(X_test)}"
        )

        # Train Random Forest
        model = RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        model.fit(
            X_train_smote,
            y_train_smote
        )

        y_pred = model.predict(X_test)

        # Evaluation metrics
        tn, fp, fn, tp = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        ).ravel()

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

        fold_results.append({
            "Feature_Set": feature_set_name,
            "Fold": fold_number,
            "Number_of_Features": len(feature_list),
            "Accuracy": accuracy,
            "Sensitivity": sensitivity,
            "Specificity": specificity,
            "Precision": precision,
            "F1-Score": f1
        })

        print(
            f"Accuracy={accuracy:.2f}% | "
            f"Sensitivity={sensitivity:.2f}% | "
            f"Specificity={specificity:.2f}% | "
            f"Precision={precision:.2f}% | "
            f"F1={f1:.2f}%"
        )

    return fold_results


def main():

    print("MIT-BIH FEATURE SELECTION")

    # Load and clean data
    df = pd.read_csv(INPUT_FILE)

    df = df.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    print("Dataset shape:", df.shape)

    print(
        "Class distribution:\n",
        df["Class"].value_counts()
    )

    # Target and record groups
    y = (df["Class"] == "Arrhythmia").astype(int)

    groups = df["Record"]

    # Record-wise cross-validation
    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Compare feature sets
    all_results = []

    feature_sets = [
        ("All 11 Features", ALL_FEATURES),
        ("Top 5 Features", TOP_5),
        ("Top 3 Features", TOP_3)
    ]

    for name, features in feature_sets:

        all_results.extend(
            evaluate_feature_set(
                df,
                y,
                groups,
                cv,
                features,
                name
            )
        )

    # Fold results
    fold_df = pd.DataFrame(all_results)

    # Summary statistics
    summary_rows = []

    metric_columns = [
        "Accuracy",
        "Sensitivity",
        "Specificity",
        "Precision",
        "F1-Score"
    ]

    # Reconstructed final summary section
    for feature_set in fold_df["Feature_Set"].unique():

        subset = fold_df[
            fold_df["Feature_Set"] == feature_set
        ]

        row = {
            "Feature_Set": feature_set,
            "Number_of_Features":
                subset["Number_of_Features"].iloc[0]
        }

        for metric in metric_columns:

            row[metric + "_Mean"] = subset[metric].mean()

            row[metric + "_SD"] = subset[metric].std()

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    print("\nFEATURE SELECTION SUMMARY")

    print(
        summary_df.round(2).to_string(index=False)
    )

    # Save results
    os.makedirs("results", exist_ok=True)

    fold_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    with pd.ExcelWriter(
        OUTPUT_EXCEL,
        engine="openpyxl"
    ) as writer:

        fold_df.to_excel(
            writer,
            sheet_name="Fold_Results",
            index=False
        )

        summary_df.to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

    print("\nCSV saved:", OUTPUT_CSV)
    print("Excel saved:", OUTPUT_EXCEL)

    print("\nFEATURE SELECTION FINISHED")


if __name__ == "__main__":
    main()
