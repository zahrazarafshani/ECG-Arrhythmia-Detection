import os
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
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
CSV_OUTPUT = "results/ml_results_smote.csv"
EXCEL_OUTPUT = "results/ml_results_smote.xlsx"

RANDOM_STATE = 42


# Define machine learning models
def create_models():

    return {

        "Decision Tree": Pipeline([
            ("classifier", DecisionTreeClassifier(
                random_state=RANDOM_STATE,
                class_weight="balanced"
            ))
        ]),

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "Random Forest": Pipeline([
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                class_weight="balanced",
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


# Evaluate model performance
def evaluate_model(
    model,
    X_train_data,
    y_train_data,
    X_test_data,
    y_test_data
):

    model.fit(X_train_data, y_train_data)

    y_pred = model.predict(X_test_data)

    cm = confusion_matrix(
        y_test_data,
        y_pred,
        labels=[0, 1]
    )

    TN, FP, FN, TP = cm.ravel()

    accuracy = accuracy_score(y_test_data, y_pred)

    sensitivity = recall_score(
        y_test_data,
        y_pred,
        zero_division=0
    )

    # Reconstructed evaluation section
    specificity = (
        TN / (TN + FP) if TN + FP > 0 else 0.0
    )

    precision = precision_score(
        y_test_data,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test_data,
        y_pred,
        zero_division=0
    )

    return {
        "Accuracy": accuracy * 100,
        "Sensitivity": sensitivity * 100,
        "Specificity": specificity * 100,
        "Precision": precision * 100,
        "F1_Score": f1 * 100,
        "TN": TN,
        "FP": FP,
        "FN": FN,
        "TP": TP
    }


def main():

    print("MIT-BIH MACHINE LEARNING CLASSIFICATION")
    print("WITH AND WITHOUT SMOTE")

    # Read data
    df = pd.read_csv(INPUT_FILE)

    print("\nDataset shape:", df.shape)
    print("\nColumns:", df.columns.tolist())

    print("\nClass distribution:")
    print(df["Class"].value_counts())

    # Remove invalid values
    df = df.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    print(
        "\nDataset after removing invalid values:",
        df.shape
    )

    # Features and target
    TARGET = "Class"
    GROUP = "Record"

    exclude_columns = [
        TARGET,
        GROUP,
        "Symbol",
        "Beat_Index"
    ]

    feature_columns = [
        col for col in df.columns
        if col not in exclude_columns
    ]

    X = df[feature_columns]
    y = df[TARGET]
    groups = df[GROUP]

    print("\nFeatures used:")

    for feature in feature_columns:
        print("-", feature)

    print("\nNumber of features:", len(feature_columns))

    # Convert target to binary
    # Normal = 0, Arrhythmia = 1
    y_binary = (y == "Arrhythmia").astype(int)

    # Record-wise train/test split
    print("\nTRAIN / TEST SPLIT")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(
        splitter.split(X, y_binary, groups=groups)
    )

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()

    y_train = y_binary.iloc[train_idx].copy()
    y_test = y_binary.iloc[test_idx].copy()

    groups_train = groups.iloc[train_idx]
    groups_test = groups.iloc[test_idx]

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print(
        "\nTraining records:",
        sorted(groups_train.unique())
    )

    print(
        "\nTesting records:",
        sorted(groups_test.unique())
    )

    # Class distribution before SMOTE
    print("\nTraining class distribution BEFORE SMOTE:")

    print(
        y_train.value_counts().rename(
            index={0: "Normal", 1: "Arrhythmia"}
        )
    )

    print("\nTesting class distribution:")

    print(
        y_test.value_counts().rename(
            index={0: "Normal", 1: "Arrhythmia"}
        )
    )

    # Apply SMOTE only to training data
    print("\nAPPLYING SMOTE")

    smote = SMOTE(random_state=RANDOM_STATE)

    X_train_smote, y_train_smote = smote.fit_resample(
        X_train, y_train
    )

    print(
        "\nTraining samples BEFORE SMOTE:",
        len(X_train)
    )

    print(
        "Training samples AFTER SMOTE:",
        len(X_train_smote)
    )

    print("\nClass distribution AFTER SMOTE:")

    print(
        pd.Series(y_train_smote).value_counts().rename(
            index={0: "Normal", 1: "Arrhythmia"}
        )
    )

    # Reconstructed model comparison section
    results = []

    experiments = [
        ("Without SMOTE", X_train, y_train),
        ("With SMOTE", X_train_smote, y_train_smote)
    ]

    for method, X_data, y_data in experiments:

        print(f"\n{method.upper()}")

        models = create_models()

        for model_name, model in models.items():

            print(f"Training {model_name}...")

            metrics = evaluate_model(
                model,
                X_data,
                y_data,
                X_test,
                y_test
            )

            results.append({
                "Model": model_name,
                "Method": method,
                **metrics
            })

    # Save results
    results_df = pd.DataFrame(results)

    os.makedirs("results", exist_ok=True)

    results_df.to_csv(CSV_OUTPUT, index=False)
    results_df.to_excel(EXCEL_OUTPUT, index=False)

    print("\nFINAL RESULTS")
    print(results_df.round(2).to_string(index=False))

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
