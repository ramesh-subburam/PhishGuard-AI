
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.pipeline import Pipeline

from src.data_loader import load_dataset
from src.url_feature_extractor import extract_url_features


def main():

    # ==========================================
    # 1. LOAD DATASET
    # ==========================================

    print("LOADING DATASET...")

    X, y = load_dataset()

    labels = y["label"].astype(int)

    # Change this value to test another platform
    platform = "repl.co"

    print(f"\nHOLDING OUT PLATFORM: {platform}")

    # ==========================================
    # 2. SPLIT DATA
    # ==========================================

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
    print("-" * 40)

    print("Training records:", len(X_train_raw))
    print("Testing records:", len(X_test_raw))

    print("\nTest class distribution:")
    print(y_test.value_counts().sort_index())

    if X_test_raw.empty:
        print("\nNo test records found.")
        return

    # ==========================================
    # 3. EXTRACT RAW URL FEATURES
    # ==========================================

    print("\nEXTRACTING TRAINING FEATURES...")

    X_train = pd.DataFrame([
        extract_url_features(url)
        for url in X_train_raw["URL"]
    ])

    print("\nEXTRACTING TEST FEATURES...")

    X_test = pd.DataFrame([
        extract_url_features(url)
        for url in X_test_raw["URL"]
    ])

    # ==========================================
    # 4. TRAIN RANDOM FOREST MODEL
    # ==========================================

    print("\nTRAINING MODEL...")

    model = Pipeline([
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

    model.fit(X_train, y_train)

    print("Training completed.")

    # ==========================================
    # 5. TEST UNSEEN PLATFORM
    # ==========================================

    print("\nTESTING UNSEEN PLATFORM...")

    predictions = model.predict(X_test)

    # Probability of legitimate class (label 1)
    legitimate_probabilities = (
        model.predict_proba(X_test)[:, 1]
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("\nUNSEEN PLATFORM RESULTS")
    print("=" * 60)

    print("Confusion matrix:")
    print(matrix)

    # ==========================================
    # 6. EVALUATE MODEL
    # ==========================================

    if (y_test == 0).sum():

        phishing_recall = recall_score(
            y_test,
            predictions,
            pos_label=0
        )

        print(
            f"\nPhishing recall: {phishing_recall:.4f}"
        )

    if (y_test == 1).sum():

        legitimate_false_alarm_rate = (
            matrix[1, 0] / matrix[1].sum()
        )

        print(
            "Legitimate false alarm rate: "
            f"{legitimate_false_alarm_rate:.4f}"
        )

    else:

        print(
            "\nLegitimate false alarm rate: "
            "Cannot calculate (no legitimate test records)."
        )

    # ==========================================
    # 7. FIND MISCLASSIFIED PHISHING URLS
    # ==========================================

    false_negative_positions = [
        i
        for i, (actual, predicted) in enumerate(
            zip(
                y_test.to_numpy(),
                predictions
            )
        )
        if actual == 0 and predicted == 1
    ]

    print("\nMISCLASSIFIED PHISHING URLS")
    print("=" * 70)

    if not false_negative_positions:

        print("No phishing URLs were missed!")

    else:

        print(
            "Showing up to 30 incorrectly classified URLs:\n"
        )

        for position in false_negative_positions[:30]:

            url = X_test_raw.iloc[position]["URL"]

            probability = (
                legitimate_probabilities[position]
            )

            print("-" * 70)

            print(f"URL: {url}")

            print(
                "Legitimate probability: "
                f"{probability:.4f}"
            )

        print("\nTOTAL MISSED PHISHING URLS:")
        print(len(false_negative_positions))

    # ==========================================
    # 8. COMPLETION
    # ==========================================

    print("\nTEST COMPLETE")


if __name__ == "__main__":
    main()
