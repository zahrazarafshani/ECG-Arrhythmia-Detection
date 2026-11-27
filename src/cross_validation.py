import os
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from imblearn.over_sampling import SMOTE


# Settings
INPUT_FILE = "results/ecg_features.csv"
CSV_OUTPUT = "results/cross_validation_results.csv"
EXCEL_OUTPUT = "results/cross_validation_results.xlsx"

RANDOM_STATE = 42
N_SPLITS = 5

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


# Define machine learning models
def create_models():

    return {

        "Decision Tree": Pipeline([
            ("classifier", DecisionTreeClassifier(
                random_state=RANDOM_STATE
            ))
        ]),

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                random_state=RANDOM_STATE
            ))
        ]),

        "Random Forest": Pipeline([
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=5
            ))
        ])
    }


# Calculate evaluation metrics
def calculate_metrics(y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    TN, FP, FN, TP = cm.ravel()

    accuracy = accuracy_score(y_true, y_pred)

    sensitivity = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    specificity = (
        TN / (TN + FP) if TN + FP > 0 else 0
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    return {
        "Accuracy": accuracy,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "Precision": precision,
        "F1-Score": f1,
        "TN": TN,
        "FP": FP,
        "FN": FN,
        "TP": TP
    }


def main():

    print("MIT-BIH RECORD-WISE 5-FOLD CROSS-VALIDATION")

    # Read dataset
    df = pd.read_csv(INPUT_FILE)

    print("\nDataset shape:", df.shape)
    print("\nColumns:", df.columns.tolist())

    # Remove invalid values
    df = df.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    print("\nDataset after cleaning:", df.shape)

    # Features, target and record groups
    X = df[FEATURE_COLUMNS].copy()

    y = (df["Class"] == "Arrhythmia").astype(int)

    groups = df["Record"]

    print("\nFeatures used:")

    for feature in FEATURE_COLUMNS:
        print("-", feature)

    print("\nNumber of features:", len(FEATURE_COLUMNS))

    print("\nClass distribution:")

    print(
        y.value_counts().rename(
            index={0: "Normal", 1: "Arrhythmia"}
        )
    )

    print("\nNumber of records:", groups.nunique())

    # Record-wise cross-validation
    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    all_results = []

    # Evaluate each model
    for model_name in create_models().keys():

        print("\nMODEL:", model_name)

        for fold_number, (train_idx, test_idx) in enumerate(
            cv.split(X, y, groups),
            start=1
        ):

            print("\nFold:", fold_number)

            X_train = X.iloc[train_idx].copy()
            X_test = X.iloc[test_idx].copy()

            y_train = y.iloc[train_idx].copy()
            y_test = y.iloc[test_idx].copy()

            train_records = groups.iloc[train_idx].unique()
            test_records = groups.iloc[test_idx].unique()

            print("Training samples:", len(X_train))
            print("Validation samples:", len(X_test))
            print("Training records:", len(train_records))
            print("Validation records:", len(test_records))

            # Apply SMOTE only to training data
            print("\nApplying SMOTE to training data...")

            smote = SMOTE(
                random_state=RANDOM_STATE
            )

            X_train_smote, y_train_smote = smote.fit_resample(
                X_train,
                y_train
            )

            print("Training before SMOTE:", len(X_train))

            print(
                "Training after SMOTE:",
                len(X_train_smote)
            )

            # Create and train model
            model = create_models()[model_name]

            print("\nTraining model...")

            model.fit(
                X_train_smote,
                y_train_smote
            )

            # Prediction
            y_pred = model.predict(X_test)

            # Evaluation
            metrics = calculate_metrics(y_test, y_pred)

            print(
                f"Accuracy: {metrics['Accuracy'] * 100:.2f}%"
            )

            print(
                f"Sensitivity: {metrics['Sensitivity'] * 100:.2f}%"
            )

            print(
                f"Specificity: {metrics['Specificity'] * 100:.2f}%"
            )

            print(
                f"Precision: {metrics['Precision'] * 100:.2f}%"
            )

            print(
                f"F1-Score: {metrics['F1-Score'] * 100:.2f}%"
            )

            # Save fold results
            all_results.append({
                "Model": model_name,
                "Fold": fold_number,
                "Training_Samples": len(X_train),
                "Training_Samples_After_SMOTE": len(X_train_smote),
                "Validation_Samples": len(X_test),
                "Training_Records": len(train_records),
                "Validation_Records": len(test_records),
                **metrics
            })

    # Results DataFrame
    results_df = pd.DataFrame(all_results)

    metric_columns = [
        "Accuracy",
        "Sensitivity",
        "Specificity",
        "Precision",
        "F1-Score"
    ]

    # Convert metrics to percentages
    for column in metric_columns:

        results_df[column] = (
            results_df[column] * 100
        ).round(2)

    # Calculate mean and standard deviation
    summary_rows = []

    for model_name in results_df["Model"].unique():

        model_data = results_df[
            results_df["Model"] == model_name
        ]

        row = {"Model": model_name}

        for metric in metric_columns:

            row[metric + "_Mean"] = round(
                model_data[metric].mean(), 2
            )

            row[metric + "_SD"] = round(
                model_data[metric].std(), 2
            )

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    # Print summary
    print("\n5-FOLD CROSS-VALIDATION SUMMARY")

    print(summary_df.to_string(index=False))

    # Save results
    os.makedirs("results", exist_ok=True)

    results_df.to_csv(CSV_OUTPUT, index=False)

    print("\nDetailed CSV saved:", CSV_OUTPUT)

    # Save Excel results
    try:

        with pd.ExcelWriter(
            EXCEL_OUTPUT,
            engine="openpyxl"
        ) as writer:

            results_df.to_excel(
                writer,
                sheet_name="Fold_Results",
                index=False
            )

            summary_df.to_excel(
                writer,
                sheet_name="Summary",
                index=False
            )

        print("\nExcel file saved:", EXCEL_OUTPUT)

    except Exception as e:

        print("\nExcel saving error:", e)

    print("\nCROSS-VALIDATION FINISHED")


if __name__ == "__main__":
    main()
