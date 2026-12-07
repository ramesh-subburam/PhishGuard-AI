
import joblib
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)

from src.url_feature_extractor import extract_url_features


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    BASE_DIR / "models" / "raw_url_rf.joblib"
)

DATA_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "phreshphish_external_test.csv"
)

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "phreshphish_predictions.csv"
)


def main():

    # ======================================
    # 1. LOAD MODEL
    # ======================================

    print("LOADING SAVED MODEL...")

    artifact = joblib.load(MODEL_PATH)

    model = artifact["pipeline"]

    feature_columns = artifact["feature_columns"]

    print("Model loaded successfully.")
    print("Expected features:", len(feature_columns))

    # ======================================
    # 2. LOAD DATASET
    # ======================================

    print("\nLOADING PHRESHPhish DATASET...")

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "url",
        "label",
        "source"
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    df = df.dropna(
        subset=["url", "label"]
    ).copy()

    df["url"] = df["url"].astype(str).str.strip()

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise"
    ).astype(int)

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Unexpected labels.")

    if df["label"].nunique() != 2:
        raise ValueError(
            "Both phishing and benign classes are required."
        )

    y_true = df["label"].to_numpy()

    print("\nDATASET SUMMARY")
    print("=" * 60)

    print("Total records:", len(df))

    print("\nClass distribution:")
    print(df["label"].value_counts().sort_index())

    # ======================================
    # 3. EXTRACT FEATURES
    # ======================================

    print("\nEXTRACTING URL FEATURES...")

    feature_rows = []

    for index, url in enumerate(df["url"], start=1):

        features = extract_url_features(url)

        feature_rows.append(features)

        if index % 100 == 0 or index == len(df):

            print(
                f"Processed {index}/{len(df)} URLs"
            )

    X_test = pd.DataFrame(feature_rows)

    # Match the original model's feature order
    missing_features = [
        feature
        for feature in feature_columns
        if feature not in X_test.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    X_test = X_test[feature_columns]

    print("\nFeature matrix:", X_test.shape)

    # ======================================
    # 4. PREDICT USING SAVED MODEL
    # ======================================

    print("\nRUNNING SAVED MODEL...")

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)

    classes = list(model.classes_)

    if 0 not in classes:
        raise ValueError(
            "Model does not contain phishing class 0."
        )

    phishing_column = classes.index(0)

    phishing_probabilities = (
        probabilities[:, phishing_column]
    )

    print("Prediction completed.")

    # ======================================
    # 5. CALCULATE METRICS
    # ======================================

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        predictions
    )

    phishing_recall = recall_score(
        y_true,
        predictions,
        pos_label=0,
        zero_division=0
    )

    phishing_precision = precision_score(
        y_true,
        predictions,
        pos_label=0,
        zero_division=0
    )

    legitimate_false_alarm_rate = (
        matrix[1, 0] / matrix[1].sum()
        if matrix[1].sum() > 0
        else float("nan")
    )

    binary_phishing_labels = (
        y_true == 0
    ).astype(int)

    phishing_auc = roc_auc_score(
        binary_phishing_labels,
        phishing_probabilities
    )

    phishing_ap = average_precision_score(
        binary_phishing_labels,
        phishing_probabilities
    )

    # ======================================
    # 6. DISPLAY RESULTS
    # ======================================

    print("\nPHRESHPhish EXTERNAL VALIDATION")
    print("=" * 65)

    print(f"Total records: {len(df)}")

    print(f"Accuracy: {accuracy:.4f}")

    print(
        f"Balanced accuracy: {balanced_accuracy:.4f}"
    )

    print(
        f"Phishing recall: {phishing_recall:.4f}"
    )

    print(
        f"Phishing precision: {phishing_precision:.4f}"
    )

    print(
        "Legitimate false alarm rate: "
        f"{legitimate_false_alarm_rate:.4f}"
    )

    print(
        f"Phishing ROC-AUC: {phishing_auc:.4f}"
    )

    print(
        f"Phishing average precision: {phishing_ap:.4f}"
    )

    # ======================================
    # 7. CLASSIFICATION REPORT
    # ======================================

    print("\nCLASSIFICATION REPORT")
    print("=" * 65)

    print(
        classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=[
                "Phishing",
                "Benign"
            ],
            zero_division=0
        )
    )

    # ======================================
    # 8. CONFUSION MATRIX
    # ======================================

    print("\nCONFUSION MATRIX")
    print("=" * 65)

    print(matrix)

    print("\nRESULT INTERPRETATION")

    print(
        "Correctly detected phishing:",
        matrix[0, 0]
    )

    print(
        "Missed phishing:",
        matrix[0, 1]
    )

    print(
        "Benign URLs incorrectly flagged:",
        matrix[1, 0]
    )

    print(
        "Correctly classified benign URLs:",
        matrix[1, 1]
    )

    # ======================================
    # 9. SAVE PREDICTIONS
    # ======================================

    results = df.copy()

    results["predicted_label"] = predictions

    results["phishing_probability"] = (
        phishing_probabilities
    )

    results["correct_prediction"] = (
        results["label"] == results["predicted_label"]
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nPREDICTIONS SAVED:")
    print(OUTPUT_PATH)

    print("\nEVALUATION COMPLETE")


if __name__ == "__main__":
    main()
