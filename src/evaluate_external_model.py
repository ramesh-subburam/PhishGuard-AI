
import joblib
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.url_feature_extractor import extract_url_features


# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "raw_url_rf.joblib"

DATA_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "external_validation.csv"
)


# ==========================================
# LOAD SAVED MODEL
# ==========================================

def load_saved_model():

    print("LOADING SAVED MODEL...")

    artifact = joblib.load(MODEL_PATH)

    feature_columns = None

    if isinstance(artifact, dict):

        print("Model artifact keys:", list(artifact.keys()))

        feature_columns = artifact.get("feature_columns")

        model = None

        # Look for the saved pipeline/model
        for value in artifact.values():

            if (
                hasattr(value, "predict")
                and hasattr(value, "predict_proba")
            ):
                model = value
                break

        if model is None:
            raise ValueError(
                "Could not find a prediction pipeline "
                "inside the saved model artifact."
            )

    else:

        model = artifact

    print("Saved model loaded successfully.")

    if feature_columns:
        print("Expected features:", len(feature_columns))

    return model, feature_columns


# ==========================================
# MAIN
# ==========================================

def main():

    # ======================================
    # 1. VERIFY FILES
    # ======================================

    print("\nCHECKING FILES...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"External dataset not found: {DATA_PATH}"
        )

    # ======================================
    # 2. LOAD MODEL AND DATASET
    # ======================================

    model, feature_columns = load_saved_model()

    print("\nLOADING EXTERNAL DATASET...")

    df = pd.read_csv(DATA_PATH)

    required_columns = ["url", "label", "source"]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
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
        raise ValueError("Unexpected labels. Expected 0 and 1.")

    print("\nDATASET SUMMARY")
    print("=" * 60)

    print("Total records:", len(df))

    print("\nClass distribution:")
    print(df["label"].value_counts().sort_index())

    print("\nSource distribution:")
    print(df["source"].value_counts())

    # ======================================
    # 3. EXTRACT FEATURES
    # ======================================

    print("\nEXTRACTING URL FEATURES...")

    feature_rows = []

    for index, url in enumerate(df["url"], start=1):

        try:
            features = extract_url_features(url)

        except Exception as error:
            raise ValueError(
                f"Feature extraction failed at row {index}. "
                f"URL: {url}. Error: {error}"
            ) from error

        feature_rows.append(features)

        if index % 1000 == 0:
            print(
                f"Processed {index}/{len(df)} URLs"
            )

    X_external = pd.DataFrame(feature_rows)

    print(
        "\nExtracted feature matrix:",
        X_external.shape
    )

    # ======================================
    # 4. MATCH TRAINING FEATURE ORDER
    # ======================================

    if feature_columns is not None:

        missing_features = [
            column
            for column in feature_columns
            if column not in X_external.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing model features: {missing_features}"
            )

        X_external = X_external[
            feature_columns
        ].copy()

    # ======================================
    # 5. DATASET QUALITY DIAGNOSTICS
    # ======================================

    print("\nDATASET FEATURE AUDIT")
    print("=" * 60)

    audit = X_external.copy()

    audit["label"] = df["label"].to_numpy()

    audit["Class"] = audit["label"].map({
        0: "Phishing",
        1: "Likely legitimate"
    })

    diagnostic_columns = [
        "URLLength",
        "DomainLength",
        "NoOfSubDomain",
        "IsHTTPS",
        "NoOfOtherSpecialCharsInURL",
    ]

    print(
        audit.groupby("Class")[
            diagnostic_columns
        ].mean().round(3).to_string()
    )

    print(
        "\nHTTPS percentage by class:"
    )

    print(
        audit.groupby("Class")["IsHTTPS"]
        .mean()
        .mul(100)
        .round(2)
    )

    # ======================================
    # 6. PREDICT WITHOUT RETRAINING
    # ======================================

    print("\nRUNNING SAVED MODEL...")

    y_true = df["label"].to_numpy()

    predictions = model.predict(X_external)

    probabilities = model.predict_proba(X_external)

    classes = list(model.classes_)

    if 0 not in classes:
        raise ValueError(
            "Saved model does not contain phishing class 0."
        )

    phishing_column = classes.index(0)

    phishing_probabilities = probabilities[
        :, phishing_column
    ]

    print("Prediction completed.")

    # ======================================
    # 7. CONFUSION MATRIX
    # ======================================

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    # ======================================
    # 8. CALCULATE METRICS
    # ======================================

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

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        predictions
    )

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    # Convert label 0 (phishing) into positive class 1
    binary_phishing_labels = (
        y_true == 0
    ).astype(int)

    phishing_auc = roc_auc_score(
        binary_phishing_labels,
        phishing_probabilities
    )

    phishing_average_precision = average_precision_score(
        binary_phishing_labels,
        phishing_probabilities
    )

    # ======================================
    # 9. PRINT FINAL RESULTS
    # ======================================

    print("\nEXTERNAL VALIDATION RESULTS")
    print("=" * 65)

    print(f"Total records: {len(df)}")

    print(
        f"Accuracy: {accuracy:.4f}"
    )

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
        "Phishing average precision: "
        f"{phishing_average_precision:.4f}"
    )

    # ======================================
    # 10. CLASSIFICATION REPORT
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
                "Likely legitimate"
            ],
            zero_division=0
        )
    )

    # ======================================
    # 11. CONFUSION MATRIX
    # ======================================

    print("\nCONFUSION MATRIX")
    print("=" * 65)

    print(matrix)

    print(
        "\nInterpretation:"
    )

    print(
        "Correctly detected phishing:",
        matrix[0, 0]
    )

    print(
        "Missed phishing:",
        matrix[0, 1]
    )

    print(
        "Legitimate URLs incorrectly flagged:",
        matrix[1, 0]
    )

    print(
        "Correctly classified likely legitimate:",
        matrix[1, 1]
    )

    # ======================================
    # 12. SAVE PREDICTIONS
    # ======================================

    results = df.copy()

    results["predicted_label"] = predictions

    results["phishing_probability"] = (
        phishing_probabilities
    )

    results["correct_prediction"] = (
        results["label"]
        == results["predicted_label"]
    )

    output_path = (
        BASE_DIR
        / "data"
        / "external"
        / "external_validation_results.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    print("\nPREDICTIONS SAVED:")
    print(output_path)

    print("\nEXTERNAL VALIDATION COMPLETE")


if __name__ == "__main__":
    main()
