
import joblib
import pandas as pd

from pathlib import Path
from urllib.parse import urlsplit

from src.url_feature_extractor import extract_url_features


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "raw_url_rf.joblib"

DATA_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "external_validation.csv"
)


def build_url(hostname, use_www=False):

    hostname = hostname.lower().strip().rstrip(".")

    if use_www and not hostname.startswith("www."):
        hostname = "www." + hostname

    return f"https://{hostname}/"


def get_phishing_probabilities(model, urls, feature_columns):

    features = pd.DataFrame([
        extract_url_features(url)
        for url in urls
    ])

    features = features[feature_columns]

    probabilities = model.predict_proba(features)

    classes = list(model.classes_)

    phishing_column = classes.index(0)

    return probabilities[:, phishing_column], features


def main():

    # ==========================================
    # 1. LOAD MODEL
    # ==========================================

    print("LOADING SAVED MODEL...")

    artifact = joblib.load(MODEL_PATH)

    model = artifact["pipeline"]

    feature_columns = artifact["feature_columns"]

    print("Model loaded.")
    print("Features:", len(feature_columns))

    # ==========================================
    # 2. LOAD EXTERNAL DATA
    # ==========================================

    print("\nLOADING TRANCO EXAMPLES...")

    df = pd.read_csv(DATA_PATH)

    tranco = df[
        df["source"] == "Tranco_likely_benign_proxy"
    ].copy()

    if tranco.empty:
        raise ValueError("No Tranco records found.")

    print("Tranco records:", len(tranco))

    # ==========================================
    # 3. EXTRACT HOSTNAMES
    # ==========================================

    hostnames = []

    for url in tranco["url"]:

        parsed = urlsplit(str(url))

        if not parsed.hostname:
            raise ValueError(
                f"Could not extract hostname: {url}"
            )

        hostnames.append(parsed.hostname)

    # ==========================================
    # 4. CREATE TWO URL VERSIONS
    # ==========================================

    original_urls = [
        build_url(host, use_www=False)
        for host in hostnames
    ]

    www_urls = [
        build_url(host, use_www=True)
        for host in hostnames
    ]

    print("\nURL CONSTRUCTION")
    print("-" * 60)

    print("Original examples:")
    for url in original_urls[:5]:
        print(url)

    print("\nModified examples:")
    for url in www_urls[:5]:
        print(url)

    # ==========================================
    # 5. PREDICT ORIGINAL URLs
    # ==========================================

    print("\nANALYZING ORIGINAL URLS...")

    original_prob, original_features = (
        get_phishing_probabilities(
            model,
            original_urls,
            feature_columns
        )
    )

    # ==========================================
    # 6. PREDICT WWW URLs
    # ==========================================

    print("\nANALYZING WWW URLS...")

    www_prob, www_features = (
        get_phishing_probabilities(
            model,
            www_urls,
            feature_columns
        )
    )

    # ==========================================
    # 7. COMPARE RESULTS
    # ==========================================

    print("\nURL CONSTRUCTION COMPARISON")
    print("=" * 75)

    results = pd.DataFrame({

        "Original probability": original_prob,

        "WWW probability": www_prob,

        "Difference": www_prob - original_prob

    })

    for column in [
        "Original probability",
        "WWW probability"
    ]:

        print(
            f"\n{column}:"
        )

        print(
            "Mean:",
            round(results[column].mean(), 4)
        )

        print(
            "Median:",
            round(results[column].median(), 4)
        )

        print(
            "Flagged phishing:",
            round(
                (results[column] >= 0.50).mean() * 100,
                2
            ),
            "%"
        )

    # ==========================================
    # 8. PROBABILITY CHANGE
    # ==========================================

    print("\nPROBABILITY CHANGE AFTER ADDING WWW")
    print("=" * 75)

    difference = results["Difference"]

    print(
        "Mean change:",
        round(difference.mean(), 4)
    )

    print(
        "Median change:",
        round(difference.median(), 4)
    )

    print(
        "URLs with lower phishing probability:",
        (difference < 0).sum()
    )

    print(
        "URLs with higher phishing probability:",
        (difference > 0).sum()
    )

    print(
        "URLs with unchanged probability:",
        (difference == 0).sum()
    )

    # ==========================================
    # 9. FEATURE COMPARISON
    # ==========================================

    selected_features = [
        "URLLength",
        "DomainLength",
        "NoOfSubDomain",
        "LetterRatioInURL",
        "SpacialCharRatioInURL",
        "IsHTTPS"
    ]

    print("\nFEATURE COMPARISON")
    print("=" * 75)

    comparison = pd.DataFrame({

        "Original": original_features[
            selected_features
        ].mean(),

        "With www": www_features[
            selected_features
        ].mean()

    })

    print(comparison.round(3).to_string())

    # ==========================================
    # 10. SAVE EXPERIMENT
    # ==========================================

    results["URL"] = original_urls

    results["URL_with_www"] = www_urls

    output_path = (
        BASE_DIR
        / "data"
        / "external"
        / "tranco_url_construction_test.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    print("\nRESULTS SAVED:")
    print(output_path)

    print("\nEXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
