
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
    roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit

from src.data_loader import load_dataset
from src.preprocessing import get_evaluation_group
from src.url_feature_extractor import extract_url_features


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models"

UCI_MODEL_PATH = MODEL_DIR / "raw_url_rf.joblib"

PHRESH_MODEL_PATH = MODEL_DIR / "phresh_only_candidate.joblib"

TRAIN_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "phreshphish_training_sample.csv"
)

TEST_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "phreshphish_external_test.csv"
)

OUTPUT_MODEL_PATH = (
    MODEL_DIR
    / "raw_url_rf_source_weighted_experiment.joblib"
)


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(urls, feature_columns, name):

    print(f"\nEXTRACTING {name.upper()} FEATURES...")

    rows = []

    total = len(urls)

    for index, url in enumerate(urls, start=1):

        rows.append(
            extract_url_features(url)
        )

        if index % 25000 == 0 or index == total:

            print(
                f"{name}: {index:,}/{total:,}"
            )

    features = pd.DataFrame(rows)

    missing = [
        column
        for column in feature_columns
        if column not in features.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    return features[feature_columns]


# ==========================================
# CREATE RANDOM FOREST
# ==========================================

def create_model():

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight=None,
                random_state=42,
                n_jobs=-1
            )
        )
    ])


# ==========================================
# EVALUATION
# ==========================================

def evaluate_model(model, X, y, model_name):

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    classes = list(model.classes_)

    phishing_index = classes.index(0)

    phishing_probabilities = (
        probabilities[:, phishing_index]
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    )

    recall = recall_score(
        y,
        predictions,
        pos_label=0,
        zero_division=0
    )

    false_alarm = (
        matrix[1, 0] / matrix[1].sum()
        if matrix[1].sum() > 0
        else 0
    )

    balanced_accuracy = balanced_accuracy_score(
        y,
        predictions
    )

    auc = roc_auc_score(
        (y == 0).astype(int),
        phishing_probabilities
    )

    print(f"\n{model_name}")
    print("=" * 65)

    print(
        f"Balanced accuracy: {balanced_accuracy:.4f}"
    )

    print(
        f"Phishing recall: {recall:.4f}"
    )

    print(
        f"Legitimate false alarm rate: {false_alarm:.4f}"
    )

    print(
        f"Phishing ROC-AUC: {auc:.4f}"
    )

    print("\nConfusion matrix:")
    print(matrix)

    return {
        "Model": model_name,
        "Balanced accuracy": balanced_accuracy,
        "Phishing recall": recall,
        "False alarm rate": false_alarm,
        "ROC-AUC": auc
    }


# ==========================================
# MAIN
# ==========================================

def main():

    # ======================================
    # 1. CHECK FILES
    # ======================================

    print("CHECKING FILES...")

    for path in [
        UCI_MODEL_PATH,
        PHRESH_MODEL_PATH,
        TRAIN_PATH,
        TEST_PATH
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

    # ======================================
    # 2. LOAD EXISTING MODELS
    # ======================================

    print("\nLOADING EXISTING MODELS...")

    uci_artifact = joblib.load(
        UCI_MODEL_PATH
    )

    phresh_artifact = joblib.load(
        PHRESH_MODEL_PATH
    )

    uci_model = uci_artifact["pipeline"]

    phresh_model = phresh_artifact["pipeline"]

    feature_columns = uci_artifact["feature_columns"]

    print("Original UCI model loaded.")
    print("Phresh-only model loaded.")

    # ======================================
    # 3. LOAD PHRESH DATA
    # ======================================

    print("\nLOADING PHRESH DATA...")

    phresh_train = pd.read_csv(TRAIN_PATH)

    phresh_test = pd.read_csv(TEST_PATH)

    phresh_train["label"] = (
        phresh_train["label"].astype(int)
    )

    phresh_test["label"] = (
        phresh_test["label"].astype(int)
    )

    train_domains = set(
        phresh_train["registered_domain"]
    )

    test_domains = set(
        phresh_test["registered_domain"]
    )

    overlap = train_domains & test_domains

    print("Phresh training records:", len(phresh_train))
    print("Phresh test records:", len(phresh_test))

    print("Domain overlap:", len(overlap))

    if overlap:
        raise ValueError(
            "Training and test domains overlap."
        )

    # ======================================
    # 4. LOAD UCI DATA
    # ======================================

    print("\nLOADING UCI DATASET...")

    X_uci, y_uci = load_dataset()

    y_uci = y_uci["label"].astype(int)

    groups = X_uci["Domain"].astype(str).apply(
        get_evaluation_group
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(
            X_uci,
            y_uci,
            groups
        )
    )

    X_uci_train_raw = X_uci.iloc[
        train_indices
    ].copy()

    X_uci_test_raw = X_uci.iloc[
        test_indices
    ].copy()

    y_uci_train = y_uci.iloc[
        train_indices
    ].to_numpy()

    y_uci_test = y_uci.iloc[
        test_indices
    ].to_numpy()

    print("UCI training records:", len(X_uci_train_raw))
    print("UCI testing records:", len(X_uci_test_raw))

    # ======================================
    # 5. EXTRACT FEATURES
    # ======================================

    X_uci_train = extract_features(
        X_uci_train_raw["URL"].tolist(),
        feature_columns,
        "UCI training"
    )

    X_uci_test = extract_features(
        X_uci_test_raw["URL"].tolist(),
        feature_columns,
        "UCI testing"
    )

    X_phresh_train = extract_features(
        phresh_train["url"].tolist(),
        feature_columns,
        "Phresh training"
    )

    X_phresh_test = extract_features(
        phresh_test["url"].tolist(),
        feature_columns,
        "Phresh testing"
    )

    y_phresh_train = phresh_train["label"].to_numpy()

    y_phresh_test = phresh_test["label"].to_numpy()

    # ======================================
    # 6. COMBINE TRAINING DATA
    # ======================================

    print("\nCOMBINING TRAINING DATA...")

    X_combined = pd.concat(
        [
            X_uci_train,
            X_phresh_train
        ],
        ignore_index=True
    )

    y_combined = np.concatenate([
        y_uci_train,
        y_phresh_train
    ])

    sources = np.concatenate([
        np.repeat("UCI", len(y_uci_train)),
        np.repeat("PhreshPhish", len(y_phresh_train))
    ])

    groups_for_weights = pd.DataFrame({
        "source": sources,
        "label": y_combined
    })

    # ======================================
    # 7. CALCULATE SOURCE-CLASS WEIGHTS
    # ======================================

    print("\nCALCULATING TRAINING WEIGHTS...")

    # There are four source/class groups:
    # UCI phishing
    # UCI legitimate
    # Phresh phishing
    # Phresh legitimate
    #
    # Each group receives equal total weight: 0.25

    group_counts = (
        groups_for_weights
        .groupby(["source", "label"])["label"]
        .transform("size")
        .to_numpy()
    )

    sample_weights = (
        1.0 / (4.0 * group_counts)
    )

    groups_for_weights["weight"] = sample_weights

    print("\nTOTAL WEIGHT BY SOURCE AND CLASS")

    print(
        groups_for_weights
        .groupby(["source", "label"])["weight"]
        .sum()
        .round(4)
        .to_string()
    )

    print(
        "\nTotal sample weight:",
        round(sample_weights.sum(), 4)
    )

    # ======================================
    # 8. TRAIN SOURCE-WEIGHTED MODEL
    # ======================================

    print("\nTRAINING SOURCE-WEIGHTED MODEL...")

    weighted_model = create_model()

    weighted_model.fit(
        X_combined,
        y_combined,
        classifier__sample_weight=sample_weights
    )

    print("Weighted model training completed.")

    # ======================================
    # 9. TEST ON PHRESH
    # ======================================

    print("\n" + "=" * 70)

    print("PHRESH EXTERNAL TEST COMPARISON")

    print("=" * 70)

    phresh_results = []

    phresh_results.append(
        evaluate_model(
            uci_model,
            X_phresh_test,
            y_phresh_test,
            "Original UCI model"
        )
    )

    phresh_results.append(
        evaluate_model(
            phresh_model,
            X_phresh_test,
            y_phresh_test,
            "Phresh-only model"
        )
    )

    phresh_results.append(
        evaluate_model(
            weighted_model,
            X_phresh_test,
            y_phresh_test,
            "Source-weighted model"
        )
    )

    # ======================================
    # 10. TEST ON UCI
    # ======================================

    print("\n" + "=" * 70)

    print("UCI HELD-OUT TEST COMPARISON")

    print("=" * 70)

    uci_results = []

    uci_results.append(
        evaluate_model(
            uci_model,
            X_uci_test,
            y_uci_test,
            "Original UCI model"
        )
    )

    uci_results.append(
        evaluate_model(
            phresh_model,
            X_uci_test,
            y_uci_test,
            "Phresh-only model"
        )
    )

    uci_results.append(
        evaluate_model(
            weighted_model,
            X_uci_test,
            y_uci_test,
            "Source-weighted model"
        )
    )

    # ======================================
    # 11. DISPLAY COMPARISON
    # ======================================

    print("\nPHRESH COMPARISON SUMMARY")
    print("=" * 85)

    print(
        pd.DataFrame(phresh_results)
        .round(4)
        .to_string(index=False)
    )

    print("\nUCI COMPARISON SUMMARY")
    print("=" * 85)

    print(
        pd.DataFrame(uci_results)
        .round(4)
        .to_string(index=False)
    )

    # ======================================
    # 12. SAVE EXPERIMENTAL MODEL
    # ======================================

    experimental_artifact = {

        "pipeline": weighted_model,

        "feature_columns": feature_columns,

        "label_mapping": {
            0: "Phishing",
            1: "Legitimate"
        },

        "feature_source": "UCI + PhreshPhish raw URLs",

        "training_strategy": (
            "Equal total weight for each source/class group"
        ),

        "evaluation_grouping": "Registered domain",

        "original_model_untouched": True

    }

    joblib.dump(
        experimental_artifact,
        OUTPUT_MODEL_PATH
    )

    print("\nEXPERIMENTAL MODEL SAVED:")
    print(OUTPUT_MODEL_PATH)

    print("\nSOURCE-WEIGHTED EXPERIMENT COMPLETE")

    print(
        "\nDo not replace the original model "
        "until the results have been reviewed."
    )


if __name__ == "__main__":
    main()
