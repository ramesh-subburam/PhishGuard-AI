
import pandas as pd

from pathlib import Path

from src.data_loader import load_dataset
from src.url_feature_extractor import extract_url_features


# ==========================================
# PATHS AND CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

EXTERNAL_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "external_validation.csv"
)

PREDICTIONS_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "external_validation_results.csv"
)

FEATURES_TO_COMPARE = [
    "URLLength",
    "DomainLength",
    "NoOfSubDomain",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_feature_matrix(urls, dataset_name):

    rows = []

    total = len(urls)

    for index, url in enumerate(urls, start=1):

        try:
            rows.append(
                extract_url_features(url)
            )

        except Exception as error:

            raise ValueError(
                f"Feature extraction failed in "
                f"{dataset_name}, row {index}: "
                f"{url}. Error: {error}"
            ) from error

        if index % 25000 == 0 or index == total:

            print(
                f"{dataset_name}: "
                f"{index}/{total} URLs processed"
            )

    return pd.DataFrame(rows)


# ==========================================
# DISPLAY FEATURE STATISTICS
# ==========================================

def display_statistics(df, group_column, title):

    print("\n" + title)
    print("=" * 90)

    summary = df.groupby(group_column)[
        FEATURES_TO_COMPARE
    ].agg(["mean", "median"])

    print(
        summary.round(3).to_string()
    )


# ==========================================
# MAIN
# ==========================================

def main():

    # ======================================
    # 1. CHECK FILES
    # ======================================

    print("CHECKING EXTERNAL FILES...")

    if not EXTERNAL_PATH.exists():
        raise FileNotFoundError(EXTERNAL_PATH)

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(PREDICTIONS_PATH)

    # ======================================
    # 2. LOAD ORIGINAL UCI DATASET
    # ======================================

    print("\nLOADING ORIGINAL UCI DATASET...")

    X_train_raw, y_train = load_dataset()

    y_train = y_train["label"].astype(int)

    print(
        "Original UCI records:",
        len(X_train_raw)
    )

    # ======================================
    # 3. LOAD EXTERNAL DATA
    # ======================================

    print("\nLOADING EXTERNAL DATA...")

    external = pd.read_csv(EXTERNAL_PATH)

    predictions = pd.read_csv(PREDICTIONS_PATH)

    if len(external) != len(predictions):
        raise ValueError(
            "External dataset and prediction files "
            "have different row counts."
        )

    if not external["url"].equals(predictions["url"]):
        raise ValueError(
            "External dataset and prediction URLs "
            "are not in the same order."
        )

    # ======================================
    # 4. EXTRACT TRAINING FEATURES
    # ======================================

    print("\nEXTRACTING UCI FEATURES...")

    training_features = extract_feature_matrix(
        X_train_raw["URL"].tolist(),
        "UCI"
    )

    training_features["Class"] = (
        y_train.map({
            0: "UCI phishing",
            1: "UCI legitimate"
        }).to_numpy()
    )

    # ======================================
    # 5. EXTRACT EXTERNAL FEATURES
    # ======================================

    print("\nEXTRACTING EXTERNAL FEATURES...")

    external_features = extract_feature_matrix(
        external["url"].tolist(),
        "External"
    )

    external_features["Class"] = (
        external["source"].to_numpy()
    )

    # ======================================
    # 6. FEATURE DISTRIBUTION COMPARISON
    # ======================================

    display_statistics(
        training_features,
        "Class",
        "ORIGINAL UCI FEATURE DISTRIBUTIONS"
    )

    display_statistics(
        external_features,
        "Class",
        "EXTERNAL FEATURE DISTRIBUTIONS"
    )

    # ======================================
    # 7. HTTPS DISTRIBUTION
    # ======================================

    print("\nHTTPS DISTRIBUTION")
    print("=" * 70)

    print("\nOriginal UCI dataset:")

    print(
        training_features.groupby("Class")["IsHTTPS"]
        .agg(
            count="count",
            https_percentage=lambda s: s.mean() * 100
        )
        .round(2)
        .to_string()
    )

    print("\nExternal dataset:")

    print(
        external_features.groupby("Class")["IsHTTPS"]
        .agg(
            count="count",
            https_percentage=lambda s: s.mean() * 100
        )
        .round(2)
        .to_string()
    )

    # ======================================
    # 8. MODEL PROBABILITY BY HTTPS
    # ======================================

    print("\nEXTERNAL MODEL SCORES BY HTTPS")
    print("=" * 90)

    score_data = external_features[
        ["IsHTTPS", "Class"]
    ].copy()

    score_data["PhishingProbability"] = (
        predictions["phishing_probability"].to_numpy()
    )

    score_data["PredictedLabel"] = (
        predictions["predicted_label"].to_numpy()
    )

    score_data["PredictedPhishing"] = (
        score_data["PredictedLabel"] == 0
    )

    for source in score_data["Class"].unique():

        source_data = score_data[
            score_data["Class"] == source
        ]

        print(f"\nSOURCE: {source}")

        summary = source_data.groupby("IsHTTPS").agg(
            records=("PhishingProbability", "count"),
            mean_phishing_probability=(
                "PhishingProbability", "mean"
            ),
            median_phishing_probability=(
                "PhishingProbability", "median"
            ),
            flagged_as_phishing_percentage=(
                "PredictedPhishing",
                lambda s: s.mean() * 100
            )
        )

        print(summary.round(4).to_string())

    # ======================================
    # 9. COMPARE URL LENGTHS
    # ======================================

    print("\nURL LENGTH COMPARISON")
    print("=" * 70)

    length_summary = pd.concat(
        {
            "UCI": training_features.groupby(
                "Class"
            )["URLLength"].describe(),

            "External": external_features.groupby(
                "Class"
            )["URLLength"].describe()
        }
    )

    print(
        length_summary.round(2).to_string()
    )

    # ======================================
    # 10. SAVE FEATURE AUDIT
    # ======================================

    combined = pd.concat(
        [
            training_features.assign(
                Dataset="UCI"
            ),
            external_features.assign(
                Dataset="External"
            )
        ],
        ignore_index=True
    )

    output_path = (
        BASE_DIR
        / "data"
        / "external"
        / "training_external_feature_audit.csv"
    )

    combined.to_csv(
        output_path,
        index=False
    )

    print("\nFEATURE AUDIT SAVED:")
    print(output_path)

    print("\nAUDIT COMPLETE")


if __name__ == "__main__":
    main()
