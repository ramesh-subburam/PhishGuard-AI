
import pandas as pd

from pathlib import Path

from src.url_feature_extractor import extract_url_features


BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "phreshphish_predictions.csv"
)


def main():

    print("LOADING PHRESHPhish PREDICTIONS...")

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(RESULTS_PATH)

    df = pd.read_csv(RESULTS_PATH)

    required = [
        "url",
        "label",
        "predicted_label",
        "phishing_probability",
        "correct_prediction"
    ]

    for column in required:

        if column not in df.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

    df["label"] = df["label"].astype(int)

    df["predicted_label"] = (
        df["predicted_label"].astype(int)
    )

    df["phishing_probability"] = (
        df["phishing_probability"].astype(float)
    )

    # ==========================================
    # 1. BASIC SUMMARY
    # ==========================================

    print("\nDATASET SUMMARY")
    print("=" * 65)

    print("Total URLs:", len(df))

    print(
        "Actual phishing:",
        (df["label"] == 0).sum()
    )

    print(
        "Actual benign:",
        (df["label"] == 1).sum()
    )

    print(
        "Correct predictions:",
        df["correct_prediction"].sum()
    )

    # ==========================================
    # 2. PROBABILITY DISTRIBUTION
    # ==========================================

    print("\nPHISHING PROBABILITY BY ACTUAL CLASS")
    print("=" * 75)

    probability_summary = (
        df.groupby("label")["phishing_probability"]
        .agg([
            "count",
            "mean",
            "median",
            "min",
            "max"
        ])
    )

    probability_summary.index = (
        probability_summary.index.map({
            0: "Phishing",
            1: "Benign"
        })
    )

    print(
        probability_summary.round(4).to_string()
    )

    print("\nPROBABILITY QUANTILES")
    print("=" * 75)

    print(
        df.groupby("label")[
            "phishing_probability"
        ].quantile([
            0.10,
            0.25,
            0.50,
            0.75,
            0.90
        ]).unstack().round(4).to_string()
    )

    # ==========================================
    # 3. EXTRACT URL FEATURES
    # ==========================================

    print("\nEXTRACTING FEATURES...")

    feature_rows = []

    for index, url in enumerate(df["url"], start=1):

        feature_rows.append(
            extract_url_features(url)
        )

        if index % 100 == 0 or index == len(df):

            print(
                f"Processed {index}/{len(df)} URLs"
            )

    features = pd.DataFrame(feature_rows)

    features["Actual class"] = (
        df["label"].map({
            0: "Phishing",
            1: "Benign"
        }).to_numpy()
    )

    # ==========================================
    # 4. FEATURE COMPARISON
    # ==========================================

    selected_features = [
        "URLLength",
        "DomainLength",
        "NoOfSubDomain",
        "NoOfLettersInURL",
        "LetterRatioInURL",
        "NoOfDegitsInURL",
        "DegitRatioInURL",
        "NoOfOtherSpecialCharsInURL",
        "SpacialCharRatioInURL",
        "IsHTTPS"
    ]

    print("\nFEATURE AVERAGES BY CLASS")
    print("=" * 85)

    print(
        features.groupby("Actual class")[
            selected_features
        ].mean().round(3).to_string()
    )

    print("\nFEATURE MEDIANS BY CLASS")
    print("=" * 85)

    print(
        features.groupby("Actual class")[
            selected_features
        ].median().round(3).to_string()
    )

    # ==========================================
    # 5. CLASSIFICATION ERROR SUMMARY
    # ==========================================

    print("\nPREDICTION ERROR SUMMARY")
    print("=" * 65)

    for label, name in [
        (0, "Phishing"),
        (1, "Benign")
    ]:

        subset = df[df["label"] == label]

        correct = (
            subset["label"]
            == subset["predicted_label"]
        ).sum()

        incorrect = len(subset) - correct

        print(f"\n{name}")

        print("Total:", len(subset))
        print("Correct:", correct)
        print("Incorrect:", incorrect)

    # ==========================================
    # 6. MOST CONFIDENTLY MISCLASSIFIED BENIGN
    # ==========================================

    false_positives = df[
        (df["label"] == 1)
        &
        (df["predicted_label"] == 0)
    ].sort_values(
        "phishing_probability",
        ascending=False
    )

    print("\nTOP 15 BENIGN URLS FLAGGED AS PHISHING")
    print("=" * 85)

    for _, row in false_positives.head(15).iterrows():

        print("\nURL:", row["url"])

        print(
            "Phishing probability:",
            round(row["phishing_probability"], 4)
        )

    # ==========================================
    # 7. MISSED PHISHING URLS
    # ==========================================

    false_negatives = df[
        (df["label"] == 0)
        &
        (df["predicted_label"] == 1)
    ].sort_values(
        "phishing_probability",
        ascending=True
    )

    print("\nTOP 15 MISSED PHISHING URLS")
    print("=" * 85)

    for _, row in false_negatives.head(15).iterrows():

        print("\nURL:", row["url"])

        print(
            "Phishing probability:",
            round(row["phishing_probability"], 4)
        )

    # ==========================================
    # 8. HTTPS DISTRIBUTION
    # ==========================================

    print("\nHTTPS DISTRIBUTION BY CLASS")
    print("=" * 65)

    print(
        features.groupby("Actual class")["IsHTTPS"]
        .mean()
        .mul(100)
        .round(2)
        .to_string()
    )

    # ==========================================
    # 9. SAVE AUDIT
    # ==========================================

    audit = pd.concat(
        [
            df.reset_index(drop=True),
            features.drop(
                columns=["Actual class"]
            ).reset_index(drop=True)
        ],
        axis=1
    )

    output_path = (
        BASE_DIR
        / "data"
        / "external"
        / "phreshphish_error_audit.csv"
    )

    audit.to_csv(
        output_path,
        index=False
    )

    print("\nAUDIT SAVED:")
    print(output_path)

    print("\nERROR ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
