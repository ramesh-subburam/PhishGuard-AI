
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
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit

from src.data_loader import load_dataset
from src.preprocessing import get_evaluation_group
from src.url_feature_extractor import extract_url_features


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "raw_url_rf.joblib"

PHRESH_TRAIN_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "phreshphish_training_sample.csv"
)

PHRESH_TEST_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "phreshphish_external_test.csv"
)

OUTPUT_MODEL_PATH = (
    BASE_DIR
    / "models"
    / "raw_url_rf_augmented_experiment.joblib"
)


# ==========================================
# MODEL CREATION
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
# FEATURE EXTRACTION
# ==========================================

def extract_features(urls, name, feature_columns):

    print(f"\nEXTRACTING {name.upper()} FEATURES...")

    rows = []

    total = len(urls)

    for index, url in enumerate(urls, start=1):

        try:

            rows.append(
                extract_url_features(url)
            )

        except Exception as error:

            raise ValueError(
                f"Feature extraction failed for {url}: {error}"
            ) from error

        if index % 25000 == 0 or index == total:

            print(
                f"{name}: {index:,}/{total:,}"
            )

    features = pd.DataFrame(rows)

    missing = [
        feature
        for feature in feature_columns
        if feature not in features.columns
    ]

    if missing:

        raise ValueError(
            f"Missing model features: {missing}"
        )

    return features[feature_columns]


# ==========================================
# EVALUATION FUNCTION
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
        "Legitimate false alarm rate": false_alarm,
        "Phishing ROC-AUC": auc,
        "Correctly detected phishing": int(matrix[0, 0]),
        "Missed phishing": int(matrix[0, 1]),
        "False alarms": int(matrix[1, 0]),
        "Correctly classified benign": int(matrix[1, 1])
    }


# ==========================================
# MAIN
# ==========================================

def main():

    # ======================================
    # 1. VERIFY FILES
    # ======================================

    print("CHECKING FILES...")

    for path in [
        MODEL_PATH,
        PHRESH_TRAIN_PATH,
        PHRESH_TEST_PATH
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

    # ======================================
    # 2. LOAD ORIGINAL MODEL
    # ======================================

    print("\nLOADING ORIGINAL MODEL...")

    artifact = joblib.load(MODEL_PATH)

    model_uci = artifact["pipeline"]

    feature_columns = artifact["feature_columns"]

    print("Original model loaded.")
    print("Features:", len(feature_columns))

    # ======================================
    # 3. LOAD PHRESH DATA
    # ======================================

    print("\nLOADING PHRESHPhish DATA...")

    phresh_train = pd.read_csv(PHRESH_TRAIN_PATH)

    phresh_test = pd.read_csv(PHRESH_TEST_PATH)

    phresh_train["label"] = (
        phresh_train["label"].astype(int)
    )

    phresh_test["label"] = (
        phresh_test["label"].astype(int)
    )

    print("Phresh training records:", len(phresh_train))
    print("Phresh test records:", len(phresh_test))

    # Verify no shared registered domains
    train_domains = set(
        phresh_train["registered_domain"].dropna()
    )

    test_domains = set(
        phresh_test["registered_domain"].dropna()
    )

    domain_overlap = train_domains & test_domains

    print(
        "Phresh training/test domain overlap:",
        len(domain_overlap)
    )

    if domain_overlap:
        raise ValueError(
            "Training and test registered domains overlap."
        )

    # ======================================
    # 4. RECREATE UCI GROUP SPLIT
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

    train_groups = set(
        groups.iloc[train_indices]
    )

    test_groups = set(
        groups.iloc[test_indices]
    )

    print("\nUCI DATA SPLIT")
    print("-" * 55)

    print("Training records:", len(X_uci_train_raw))
    print("Testing records:", len(X_uci_test_raw))

    print(
        "Group overlap:",
        len(train_groups & test_groups)
    )

    if train_groups & test_groups:
        raise ValueError("UCI group leakage detected.")

    # ======================================
    # 5. EXTRACT UCI FEATURES
    # ======================================

    X_uci_train = extract_features(
        X_uci_train_raw["URL"].tolist(),
        "UCI training",
        feature_columns
    )

    X_uci_test = extract_features(
        X_uci_test_raw["URL"].tolist(),
        "UCI testing",
        feature_columns
    )

    # ======================================
    # 6. EXTRACT PHRESH FEATURES
    # ======================================

    X_phresh_train = extract_features(
        phresh_train["url"].tolist(),
        "Phresh training",
        feature_columns
    )

    X_phresh_test = extract_features(
        phresh_test["url"].tolist(),
        "Phresh testing",
        feature_columns
    )

    y_phresh_train = phresh_train["label"].to_numpy()

    y_phresh_test = phresh_test["label"].to_numpy()

    # ======================================
    # 7. TRAIN PHRESH-ONLY MODEL
    # ======================================

    print("\nTRAINING MODEL B: PHRESH ONLY...")

    model_phresh = create_model()

    model_phresh.fit(
        X_phresh_train,
        y_phresh_train
    )

    print("Phresh-only model trained.")

    # ======================================
    # 8. TRAIN COMBINED MODEL
    # ======================================

    print("\nCREATING COMBINED TRAINING DATA...")

    X_combined = pd.concat(
        [
            X_uci_train,
            X_phresh_train
        ],
        ignore_index=True
    )

    y_combined = pd.concat(
        [
            pd.Series(y_uci_train),
            pd.Series(y_phresh_train)
        ],
        ignore_index=True
    )

    print("UCI training records:", len(X_uci_train))
    print("Phresh training records:", len(X_phresh_train))
    print("Combined records:", len(X_combined))

    print("\nCOMBINED CLASS DISTRIBUTION")

    print(
        y_combined.value_counts().sort_index()
    )

    print("\nTRAINING MODEL C: UCI + PHRESH...")

    model_combined = create_model()

    model_combined.fit(
        X_combined,
        y_combined
    )

    print("Combined model trained.")

    # ======================================
    # 9. EVALUATE ON PHRESH HELD-OUT TEST
    # ======================================

    print("\n" + "=" * 70)

    print("EXTERNAL PHRESHPhish TEST COMPARISON")

    print("=" * 70)

    results = []

    results.append(
        evaluate_model(
            model_uci,
            X_phresh_test,
            y_phresh_test,
            "Model A: Original UCI"
        )
    )

    results.append(
        evaluate_model(
            model_phresh,
            X_phresh_test,
            y_phresh_test,
            "Model B: Phresh only"
        )
    )

    results.append(
        evaluate_model(
            model_combined,
            X_phresh_test,
            y_phresh_test,
            "Model C: UCI + Phresh"
        )
    )

    # ======================================
    # 10. EVALUATE UCI HELD-OUT TEST
    # ======================================

    print("\n" + "=" * 70)

    print("UCI HELD-OUT TEST COMPARISON")

    print("=" * 70)

    uci_results = []

    uci_results.append(
        evaluate_model(
            model_uci,
            X_uci_test,
            y_uci_test,
            "Original UCI model"
        )
    )

    uci_results.append(
        evaluate_model(
            model_combined,
            X_uci_test,
            y_uci_test,
            "Combined UCI + Phresh model"
        )
    )

    # ======================================
    # 11. DISPLAY SUMMARY
    # ======================================

    print("\nPHRESH EXTERNAL COMPARISON SUMMARY")
    print("=" * 90)

    print(
        pd.DataFrame(results).round(4).to_string(
            index=False
        )
    )

    print("\nUCI HELD-OUT COMPARISON SUMMARY")
    print("=" * 90)

    print(
        pd.DataFrame(uci_results).round(4).to_string(
            index=False
        )
    )

    # ======================================
    # 12. SAVE EXPERIMENTAL MODEL
    # ======================================

    experimental_artifact = {

        "pipeline": model_combined,

        "feature_columns": feature_columns,

        "label_mapping": {
            0: "Phishing",
            1: "Legitimate"
        },

        "feature_source": "UCI + PhreshPhish raw URLs",

        "experiment": "combined_training_experiment",

        "evaluation_grouping": "registered domain",

        "original_model_untouched": True

    }

    joblib.dump(
        experimental_artifact,
        OUTPUT_MODEL_PATH
    )

    print("\nEXPERIMENTAL MODEL SAVED:")
    print(OUTPUT_MODEL_PATH)

    print("\nCOMPARISON COMPLETE")

    print(
        "\nIMPORTANT: This is an experimental model. "
        "Do not replace the original saved model until "
        "the results have been reviewed."
    )


if __name__ == "__main__":
    main()
