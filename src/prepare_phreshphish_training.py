
import json
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlsplit

import pandas as pd
import pyarrow.parquet as pq
import tldextract

from huggingface_hub import hf_hub_download

from src.data_loader import load_dataset as load_uci_dataset


# ==========================================
# CONFIGURATION
# ==========================================

DATASET_REPO = "phreshphish/phreshphish"

DATASET_REVISION = (
    "eca603e0ecd4f698f8d4d226c088659e72681239"
)

PARQUET_FILES = [
    "data/train-000.parquet",
    "data/train-001.parquet"
]

BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = BASE_DIR / "data" / "external"


# ==========================================
# REGISTERED DOMAIN EXTRACTION
# ==========================================

def get_registered_domain(value):

    if not isinstance(value, str):
        return ""

    value = value.strip()

    if not value:
        return ""

    try:
        parsed = (
            urlsplit(value)
            if "://" in value
            else urlsplit("//" + value)
        )

        hostname = parsed.hostname

        if not hostname:
            return ""

        hostname = hostname.lower().rstrip(".")

        extracted = tldextract.extract(hostname)

        if extracted.domain and extracted.suffix:
            return f"{extracted.domain}.{extracted.suffix}"

        return ""

    except (ValueError, AttributeError):
        return ""


# ==========================================
# BUILD EXCLUDED DOMAIN SET
# ==========================================

def get_excluded_domains():

    excluded = set()

    print("\nLOADING UCI DATASET...")

    X, _ = load_uci_dataset()

    for domain in X["Domain"]:

        registered = get_registered_domain(domain)

        if registered:
            excluded.add(registered)

    print("UCI domains:", len(excluded))

    # Previous PhishTank test domains
    phishtank_path = OUTPUT_DIR / "external_phishing.csv"

    if phishtank_path.exists():

        print("\nLOADING PHISHTANK DOMAINS...")

        phishtank = pd.read_csv(phishtank_path)

        for url in phishtank["url"]:

            registered = get_registered_domain(url)

            if registered:
                excluded.add(registered)

    # Held-out PhreshPhish test domains
    test_path = OUTPUT_DIR / "phreshphish_external_test.csv"

    if not test_path.exists():
        raise FileNotFoundError(
            "Held-out PhreshPhish test dataset is missing."
        )

    print("\nLOADING HELD-OUT TEST DOMAINS...")

    test_df = pd.read_csv(test_path)

    for url in test_df["url"]:

        registered = get_registered_domain(url)

        if registered:
            excluded.add(registered)

    print("\nTotal excluded domains:", len(excluded))

    return excluded


# ==========================================
# DOWNLOAD SHARD
# ==========================================

def download_shard(filename):

    print("\nDOWNLOADING:", filename)

    path = hf_hub_download(
        repo_id=DATASET_REPO,
        filename=filename,
        repo_type="dataset",
        revision=DATASET_REVISION
    )

    print("Downloaded or retrieved from cache:", path)

    return path


# ==========================================
# PROCESS SHARD
# ==========================================

def process_shard(
    file_path,
    excluded_domains,
    records_by_domain,
    conflicting_domains,
    counts
):

    parquet_file = pq.ParquetFile(file_path)

    print(
        "Rows in shard:",
        parquet_file.metadata.num_rows
    )

    scanned = 0

    for batch in parquet_file.iter_batches(
        batch_size=500,
        columns=["url", "label", "date"]
    ):

        for row in batch.to_pylist():

            scanned += 1

            if scanned % 500 == 0:

                print(
                    f"Processed: {scanned:,} | "
                    f"Phishing: {counts['phish']:,} | "
                    f"Benign: {counts['benign']:,}"
                )

            url = row.get("url")

            label = str(
                row.get("label", "")
            ).strip().lower()

            if not isinstance(url, str) or not url.strip():
                continue

            if label not in {"phish", "benign"}:
                continue

            domain = get_registered_domain(url)

            if not domain:
                continue

            if domain in excluded_domains:
                continue

            if domain in conflicting_domains:
                continue

            # One URL per registered domain
            if domain in records_by_domain:

                existing_label = records_by_domain[
                    domain
                ]["original_label"]

                # Remove domains with conflicting labels
                if existing_label != label:

                    del records_by_domain[domain]

                    counts[existing_label] -= 1

                    conflicting_domains.add(domain)

                continue

            records_by_domain[domain] = {
                "url": url.strip(),
                "original_label": label,
                "label": 0 if label == "phish" else 1,
                "registered_domain": domain,
                "date": str(row.get("date", ""))
            }

            counts[label] += 1

    print("Finished processing rows:", scanned)


# ==========================================
# MAIN
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("PREPARING DOMAIN EXCLUSIONS...")

    excluded_domains = get_excluded_domains()

    records_by_domain = {}

    conflicting_domains = set()

    counts = {
        "phish": 0,
        "benign": 0
    }

    # --------------------------------------
    # PROCESS BOTH TRAINING SHARDS
    # --------------------------------------

    for filename in PARQUET_FILES:

        path = download_shard(filename)

        print("\nPROCESSING SHARD:", filename)

        process_shard(
            path,
            excluded_domains,
            records_by_domain,
            conflicting_domains,
            counts
        )

        print("\nCUMULATIVE TRAINING DATA")

        print("Phishing:", counts["phish"])

        print("Benign:", counts["benign"])

        print("Unique domains:", len(records_by_domain))

    # --------------------------------------
    # CREATE DATAFRAME
    # --------------------------------------

    training = pd.DataFrame(
        list(records_by_domain.values())
    )

    if training.empty:
        raise ValueError("No usable training records found.")

    # --------------------------------------
    # FINAL SUMMARY
    # --------------------------------------

    print("\nCOMBINED TRAINING DATA")
    print("=" * 60)

    print("Total:", len(training))

    print(
        training["label"]
        .value_counts()
        .sort_index()
    )

    # --------------------------------------
    # SAVE TRAINING CSV
    # --------------------------------------

    output_path = (
        OUTPUT_DIR / "phreshphish_training_sample.csv"
    )

    training.to_csv(
        output_path,
        index=False
    )

    # --------------------------------------
    # SAVE METADATA
    # --------------------------------------

    metadata = {
        "dataset": DATASET_REPO,
        "revision": DATASET_REVISION,
        "split": "train",
        "parquet_files": PARQUET_FILES,
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_records": len(training),
        "phishing_records": counts["phish"],
        "benign_records": counts["benign"],
        "uci_overlap_removed": True,
        "phishtank_overlap_removed": True,
        "phreshphish_test_overlap_removed": True,
        "one_url_per_registered_domain": True,
        "conflicting_domains_removed": True,
        "html_used": False,
        "label_mapping": {
            "phish": 0,
            "benign": 1
        },
        "license": "CC-BY-4.0"
    }

    metadata_path = (
        OUTPUT_DIR / "phreshphish_training_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nTRAINING DATA SAVED:")
    print(output_path)

    print("\nMETADATA SAVED:")
    print(metadata_path)

    print("\nPREPARATION COMPLETE")


if __name__ == "__main__":
    main()
