import os
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.inspection import permutation_importance

from imblearn.over_sampling import SMOTE


# Settings
INPUT_FILE = "results/ecg_features.csv"
OUTPUT_CSV = "results/feature_importance.csv"
OUTPUT_EXCEL = "results/feature_importance.xlsx"

RANDOM_STATE = 42

FEATURE_COLUMNS = [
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


def main():

    print("MIT-BIH FEATURE IMPORTANCE")

    # Load and clean data
    df = pd.read_csv(INPUT_FILE)

    df = df.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    print("\nDataset shape:", df.shape)

    # Features, target and record groups
    X = df[FEATURE_COLUMNS].copy()

    y = (df["Class"] == "Arrhythmia").astype(int)

    groups = df["Record"]

    # Use the first cross-validation fold
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(
        cv.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Apply SMOTE to training data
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

    # Train Random Forest
    print("\nTraining Random Forest...")

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(
        X_train_smote,
        y_train_smote
    )

    # Gini feature importance
    print("\nCalculating feature importance...")

    importance_df = pd.DataFrame({
        "Feature": FEATURE_COLUMNS,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)

    # Convert importance scores to percentages
    importance_df["Importance_Percent"] = (
        importance_df["Importance"] * 100
    ).round(2)

    print("\nRANDOM FOREST FEATURE IMPORTANCE")

    print(
        importance_df[
            ["Feature", "Importance_Percent"]
        ].to_string(index=False)
    )

    # Permutation importance
    print("\nCALCULATING PERMUTATION IMPORTANCE")

    perm = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        scoring="f1"
    )

    permutation_df = pd.DataFrame({
        "Feature": FEATURE_COLUMNS,
        "Permutation_Importance_Mean": perm.importances_mean,
        "Permutation_Importance_SD": perm.importances_std
    }).sort_values(
        "Permutation_Importance_Mean",
        ascending=False
    ).reset_index(drop=True)

    print(
        permutation_df.to_string(index=False)
    )

    # Save results
    os.makedirs("results", exist_ok=True)

    importance_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("\nCSV saved:")
    print(OUTPUT_CSV)

    # Save both importance methods in Excel
    with pd.ExcelWriter(
        OUTPUT_EXCEL,
        engine="openpyxl"
    ) as writer:

        importance_df.to_excel(
            writer,
            sheet_name="Gini_Importance",
            index=False
        )

        permutation_df.to_excel(
            writer,
            sheet_name="Permutation_Importance",
            index=False
        )

    print("\nExcel saved:")
    print(OUTPUT_EXCEL)

    print("\nFEATURE IMPORTANCE FINISHED")


if __name__ == "__main__":
    main()
