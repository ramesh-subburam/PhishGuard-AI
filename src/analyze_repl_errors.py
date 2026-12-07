
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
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

    platform = "repl.co"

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

    print("\nTRAINING RECORDS:", len(X_train_raw))
    print("TESTING RECORDS:", len(X_test_raw))

    # ==========================================
    # 2. EXTRACT URL FEATURES
    # ==========================================

    print("\nEXTRACTING FEATURES...")

    X_train = pd.DataFrame([
        extract_url_features(url)
        for url in X_train_raw["URL"]
    ])

    X_test = pd.DataFrame([
        extract_url_features(url)
        for url in X_test_raw["URL"]
    ])

    # ==========================================
    # 3. TRAIN MODEL
    # ==========================================

    print("\nTRAINING MODEL...")

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    # ==========================================
    # 4. PREDICT
    # ==========================================

    print("\nANALYZING PREDICTIONS...")

    predictions = model.predict(X_test)

    legitimate_probabilities = (
        model.predict_proba(X_test)[:, 1]
    )

    actual = y_test.to_numpy()

    # Correctly detected phishing URLs
    detected_mask = (
        (actual == 0) & (predictions == 0)
    )

    # Missed phishing URLs
    missed_mask = (
        (actual == 0) & (predictions == 1)
    )

    detected_features = X_test.loc[detected_mask]
    missed_features = X_test.loc[missed_mask]

    print("\nRESULT SUMMARY")
    print("=" * 60)

    print(
        "Correctly detected phishing:",
        len(detected_features)
    )

    print(
        "Missed phishing:",
        len(missed_features)
    )

    # ==========================================
    # 5. COMPARE FEATURE AVERAGES
    # ==========================================

    print("\nFEATURE COMPARISON: AVERAGES")
    print("=" * 75)

    comparison = pd.DataFrame({
        "Detected phishing": detected_features.mean(),
        "Missed phishing": missed_features.mean()
    })

    comparison["Difference"] = (
        comparison["Missed phishing"]
        - comparison["Detected phishing"]
    )

    print(comparison.round(3).to_string())

    # ==========================================
    # 6. COMPARE FEATURE MEDIANS
    # ==========================================

    print("\nFEATURE COMPARISON: MEDIANS")
    print("=" * 75)

    median_comparison = pd.DataFrame({
        "Detected phishing": detected_features.median(),
        "Missed phishing": missed_features.median()
    })

    median_comparison["Difference"] = (
        median_comparison["Missed phishing"]
        - median_comparison["Detected phishing"]
    )

    print(median_comparison.round(3).to_string())

    # ==========================================
    # 7. INSPECT MOST CONFIDENTLY MISSED URLS
    # ==========================================

    print("\nTOP 10 MISSED PHISHING URLS")
    print("=" * 75)

    missed_positions = [
        i for i in range(len(actual))
        if missed_mask[i]
    ]

    missed_positions.sort(
        key=lambda i: legitimate_probabilities[i],
        reverse=True
    )

    for position in missed_positions[:10]:

        print("\n" + "-" * 75)

        print(
            "URL:",
            X_test_raw.iloc[position]["URL"]
        )

        print(
            "Legitimate probability:",
            round(
                legitimate_probabilities[position],
                4
            )
        )

        print("\nExtracted features:")

        print(
            X_test.iloc[position].to_string()
        )

    # ==========================================
    # 8. COMPLETE
    # ==========================================

    print("\nANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
