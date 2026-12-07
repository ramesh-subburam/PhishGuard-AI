
import joblib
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
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from src.data_loader import load_dataset
from src.preprocessing import get_evaluation_group
from src.url_feature_extractor import extract_url_features


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "phreshphish_training_sample.csv"
)

OUTPUT_MODEL = (
    BASE_DIR
    / "models"
    / "phresh_only_candidate.joblib"
)


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(urls, feature_columns, name):

    print(f"\nEXTRACTING {name.upper()} FEATURES...")

    rows = []

    for index, url in enumerate(urls, start=1):

        rows.append(
            extract_url_features(url)
        )

        if index % 10000 == 0 or index == len(urls):

            print(
                f"Processed {index:,}/{len(urls):,}"
            )

    features = pd.DataFrame(rows)

    return features[feature_columns]


# ==========================================
# MODEL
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
                n_estimators=200,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1
            )
        )
    ])


# ==========================================
# MAIN
# ==========================================

def main():

    # ======================================
    # 1. LOAD PHRESH TRAINING DATA
    # ======================================

    print("LOADING PHRESH TRAINING DATA...")

    phresh = pd.read_csv(TRAIN_PATH)

    phresh["label"] = (
        phresh["label"].astype(int)
    )

    print("Training records:", len(phresh))

    print(
        phresh["label"].value_counts().sort_index()
    )

    # ======================================
    # 2. LOAD UCI DATASET
    # ======================================

    print("\nLOADING UCI DATASET...")

    X_uci, y_uci = load_dataset()

    labels = y_uci["label"].astype(int)

    # Reproduce the original domain-grouped split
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
            labels,
            groups
        )
    )

    X_uci_test_raw = X_uci.iloc[
        test_indices
    ].copy()

    y_uci_test = labels.iloc[
        test_indices
    ].to_numpy()

    train_groups = set(
        groups.iloc[train_indices]
    )

    test_groups = set(
        groups.iloc[test_indices]
    )

    print("\nUCI TEST SET")
    print("-" * 50)

    print("Testing records:", len(X_uci_test_raw))

    print(
        "Domain group overlap:",
        len(train_groups & test_groups)
    )

    # ======================================
    # 3. LOAD MODEL FEATURE DEFINITIONS
    # ======================================

    original_artifact = joblib.load(
        BASE_DIR / "models" / "raw_url_rf.joblib"
    )

    feature_columns = original_artifact[
        "feature_columns"
    ]

    # ======================================
    # 4. EXTRACT FEATURES
    # ======================================

    X_train = extract_features(
        phresh["url"].tolist(),
        feature_columns,
        "Phresh training"
    )

    X_test = extract_features(
        X_uci_test_raw["URL"].tolist(),
        feature_columns,
        "UCI held-out testing"
    )

    y_train = phresh["label"].to_numpy()

    # ======================================
    # 5. TRAIN PHRESH-ONLY MODEL
    # ======================================

    print("\nTRAINING PHRESH-ONLY MODEL...")

    model = create_model()

    model.fit(
        X_train,
        y_train
    )

    print("Training completed.")

    # ======================================
    # 6. EVALUATE ON UCI TEST SET
    # ======================================

    print("\nTESTING ON UCI HELD-OUT DATA...")

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)

    classes = list(model.classes_)

    phishing_index = classes.index(0)

    phishing_probabilities = (
        probabilities[:, phishing_index]
    )

    matrix = confusion_matrix(
        y_uci_test,
        predictions,
        labels=[0, 1]
    )

    recall = recall_score(
        y_uci_test,
        predictions,
        pos_label=0,
        zero_division=0
    )

    false_alarm = (
        matrix[1, 0] / matrix[1].sum()
    )

    balanced_accuracy = balanced_accuracy_score(
        y_uci_test,
        predictions
    )

    auc = roc_auc_score(
        (y_uci_test == 0).astype(int),
        phishing_probabilities
    )

    # ======================================
    # 7. PRINT RESULTS
    # ======================================

    print("\nPHRESH-ONLY MODEL ON UCI")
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

    print("\nCONFUSION MATRIX")

    print(matrix)

    print("\nCorrectly detected phishing:", matrix[0, 0])
    print("Missed phishing:", matrix[0, 1])
    print("Legitimate false alarms:", matrix[1, 0])
    print("Correctly classified legitimate:", matrix[1, 1])

    # ======================================
    # 8. SAVE MODEL SEPARATELY
    # ======================================

    candidate = {

        "pipeline": model,

        "feature_columns": feature_columns,

        "label_mapping": {
            0: "Phishing",
            1: "Legitimate"
        },

        "feature_source": "PhreshPhish raw URLs",

        "evaluation_grouping": "UCI registered domain",

        "experiment": "Phresh-only cross-dataset test"

    }

    joblib.dump(
        candidate,
        OUTPUT_MODEL
    )

    print("\nCANDIDATE MODEL SAVED:")
    print(OUTPUT_MODEL)

    print("\nCROSS-DATASET TEST COMPLETE")

    print(
        "\nOriginal model remains untouched."
    )


if __name__ == "__main__":
    main()
