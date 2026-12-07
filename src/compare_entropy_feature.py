
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.pipeline import Pipeline

from src.data_loader import load_dataset
from src.url_feature_extractor import extract_url_features


def create_model():

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ))
    ])


def main():

    # ==========================================
    # 1. LOAD DATASET
    # ==========================================

    print("LOADING DATASET...")

    X, y = load_dataset()

    labels = y["label"].astype(int)

    platform = "firebaseapp.com"

    domains = X["Domain"].astype(str).str.lower()

    test_mask = (
        domains.str.endswith("." + platform)
        | (domains == platform)
    )

    train_mask = ~test_mask

    X_train_raw = X.loc[train_mask]
    X_test_raw = X.loc[test_mask]

    y_train = labels.loc[train_mask]
    y_test = labels.loc[test_mask]

    print("\nDATA SPLIT")
    print("=" * 60)

    print("Training records:", len(X_train_raw))
    print("Testing records:", len(X_test_raw))

    print("\nTest class distribution:")
    print(y_test.value_counts().sort_index())

    if X_train_raw.empty or X_test_raw.empty:
        print("\nERROR: Training or test data is empty.")
        return

    # ==========================================
    # 2. EXTRACT ALL 16 FEATURES
    # ==========================================

    print("\nEXTRACTING TRAINING FEATURES...")

    X_train_16 = pd.DataFrame([
        extract_url_features(url)
        for url in X_train_raw["URL"]
    ])

    print("\nEXTRACTING TEST FEATURES...")

    X_test_16 = pd.DataFrame([
        extract_url_features(url)
        for url in X_test_raw["URL"]
    ])

    # ==========================================
    # 3. CREATE 15-FEATURE DATA
    # ==========================================

    X_train_15 = X_train_16.drop(
        columns=["HostnameEntropy"]
    )

    X_test_15 = X_test_16.drop(
        columns=["HostnameEntropy"]
    )

    print("\nFEATURE SETS")
    print("-" * 60)

    print("Model A features:", X_train_15.shape[1])
    print("Model B features:", X_train_16.shape[1])

    # ==========================================
    # 4. TRAIN MODEL A: ORIGINAL 15 FEATURES
    # ==========================================

    print("\nTRAINING MODEL A: 15 FEATURES...")

    model_15 = create_model()

    model_15.fit(X_train_15, y_train)

    predictions_15 = model_15.predict(X_test_15)

    print("Model A training completed.")

    # ==========================================
    # 5. TRAIN MODEL B: NEW 16 FEATURES
    # ==========================================

    print("\nTRAINING MODEL B: 16 FEATURES...")

    model_16 = create_model()

    model_16.fit(X_train_16, y_train)

    predictions_16 = model_16.predict(X_test_16)

    print("Model B training completed.")

    # ==========================================
    # 6. EVALUATE BOTH MODELS
    # ==========================================

    matrix_15 = confusion_matrix(
        y_test,
        predictions_15,
        labels=[0, 1]
    )

    matrix_16 = confusion_matrix(
        y_test,
        predictions_16,
        labels=[0, 1]
    )

    if (y_test == 0).sum() == 0:
        print("\nERROR: No phishing URLs in the test set.")
        return

    recall_15 = recall_score(
        y_test,
        predictions_15,
        pos_label=0,
        zero_division=0
    )

    recall_16 = recall_score(
        y_test,
        predictions_16,
        pos_label=0,
        zero_division=0
    )

    print("\nMODEL COMPARISON")
    print("=" * 70)

    print(
        f"{'Metric':<30}"
        f"{'15 Features':>18}"
        f"{'16 Features':>18}"
    )

    print("-" * 70)

    print(
        f"{'Phishing recall':<30}"
        f"{recall_15:>17.4%}"
        f"{recall_16:>18.4%}"
    )

    print(
        f"{'Correctly detected':<30}"
        f"{matrix_15[0, 0]:>18}"
        f"{matrix_16[0, 0]:>18}"
    )

    print(
        f"{'Missed phishing':<30}"
        f"{matrix_15[0, 1]:>18}"
        f"{matrix_16[0, 1]:>18}"
    )

    # ==========================================
    # 7. SHOW IMPROVEMENT OR DEGRADATION
    # ==========================================

    difference = (recall_16 - recall_15) * 100

    print("\nHOSTNAME ENTROPY IMPACT")
    print("=" * 60)

    print(
        f"Recall change: {difference:+.2f} percentage points"
    )

    if difference > 0:
        print("Result: The 16-feature model improved phishing recall.")

    elif difference < 0:
        print("Result: The 16-feature model reduced phishing recall.")

    else:
        print("Result: No change in phishing recall.")

    # ==========================================
    # 8. CONFUSION MATRICES
    # ==========================================

    print("\nMODEL A CONFUSION MATRIX")
    print(matrix_15)

    print("\nMODEL B CONFUSION MATRIX")
    print(matrix_16)

    # ==========================================
    # 9. HOSTNAME ENTROPY FEATURE IMPORTANCE
    # ==========================================

    classifier = model_16.named_steps["classifier"]

    importance = pd.Series(
        classifier.feature_importances_,
        index=X_train_16.columns
    ).sort_values(ascending=False)

    print("\nMODEL B FEATURE IMPORTANCE")
    print("=" * 60)

    print(importance.round(5).to_string())

    print(
        "\nHostnameEntropy importance:",
        round(importance["HostnameEntropy"], 5)
    )

    # ==========================================
    # 10. COMPLETE
    # ==========================================

    print("\nCOMPARISON COMPLETE")


if __name__ == "__main__":
    main()
