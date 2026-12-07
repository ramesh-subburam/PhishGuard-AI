
import json
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlsplit

import pandas as pd
import pyarrow.parquet as pq

from huggingface_hub import hf_hub_download

from src.data_loader import load_dataset as load_uci_dataset
import tldextract


# ==========================================
# CONFIGURATION
# ==========================================

DATASET_REPO = "phreshphish/phreshphish"

# Pin the dataset version for reproducibility
DATASET_REVISION = (
    "eca603e0ecd4f698f8d4d226c088659e72681239"
)

# Download only the first, smallest test shard
PARQUET_FILE = "data/test-000.parquet"

MAX_PER_CLASS = 500

MIN_PER_CLASS = 100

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

        if "://" in value:
            parsed = urlsplit(value)
        else:
            parsed = urlsplit("//" + value)

        hostname = parsed.hostname

        if not hostname:
            return ""

        hostname = hostname.lower().rstrip(".")

        extracted = tldextract.extract(hostname)

        if extracted.domain and extracted.suffix:

            return (
                f"{extracted.domain}."
                f"{extracted.suffix}"
            )

        return ""

    except (ValueError, AttributeError):
        return ""


# ==========================================
# LOAD UCI DOMAINS
# ==========================================

def get_uci_domains():

    print("\nLOADING UCI DATASET...")

    X, y = load_uci_dataset()

    domains = set()

    for domain in X["Domain"]:

        registered = get_registered_domain(domain)

        if registered:
            domains.add(registered)

    print(
        "UCI registered domains:",
        len(domains)
    )

    return domains


# ==========================================
# LOAD PREVIOUS PHISHTANK DOMAINS
# ==========================================

def get_previous_phishtank_domains():

    path = (
        OUTPUT_DIR
        / "external_phishing.csv"
    )

    domains = set()

    if not path.exists():

        print("\nNo previous PhishTank data found.")

        return domains

    print("\nCHECKING PREVIOUS PHISHTANK DATA...")

    previous = pd.read_csv(path)

    if "url" not in previous.columns:
        return domains

    for url in previous["url"]:

        registered = get_registered_domain(url)

        if registered:
            domains.add(registered)

    print(
        "Previously tested phishing domains:",
        len(domains)
    )

    return domains


# ==========================================
# DOWNLOAD ONE SMALL PARQUET SHARD
# ==========================================

def download_small_shard():

    print("\nDOWNLOADING PHRESHPhish TEST SHARD...")

    print("Repository:", DATASET_REPO)
    print("File:", PARQUET_FILE)

    print(
        "Only one Parquet file will be downloaded."
    )

    file_path = hf_hub_download(
        repo_id=DATASET_REPO,
        filename=PARQUET_FILE,
        repo_type="dataset",
        revision=DATASET_REVISION
    )

    print("\nDOWNLOAD COMPLETE.")
    print("Cached file:", file_path)

    return file_path


# ==========================================
# READ SELECTED COLUMNS IN SMALL BATCHES
# ==========================================

def read_and_filter_shard(file_path, excluded_domains):

    print("\nREADING PARQUET METADATA...")

    parquet_file = pq.ParquetFile(file_path)

    print(
        "Rows in this shard:",
        parquet_file.metadata.num_rows
    )

    print(
        "Row groups:",
        parquet_file.metadata.num_row_groups
    )

    print("\nPROCESSING URL AND LABEL COLUMNS...")

    # HTML is deliberately excluded.
    required_columns = [
        "url",
        "label",
        "date"
    ]

    records_by_domain = {}

    conflicting_domains = set()

    counts = {
        "phish": 0,
        "benign": 0
    }

    scanned = 0

    for batch in parquet_file.iter_batches(
        batch_size=500,
        columns=required_columns
    ):

        rows = batch.to_pylist()

        for row in rows:

            scanned += 1

            if scanned % 500 == 0:

                print(
                    f"Scanned: {scanned:,} | "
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

            registered_domain = get_registered_domain(url)

            if not registered_domain:
                continue

            # Remove UCI and previous PhishTank overlap
            if registered_domain in excluded_domains:
                continue

            if registered_domain in conflicting_domains:
                continue

            # Keep one URL per registered domain
            if registered_domain in records_by_domain:

                existing_label = records_by_domain[
                    registered_domain
                ]["original_label"]

                if existing_label != label:

                    del records_by_domain[
                        registered_domain
                    ]

                    counts[existing_label] -= 1

                    conflicting_domains.add(
                        registered_domain
                    )

                continue

            records_by_domain[registered_domain] = {

                "url": url.strip(),

                "original_label": label,

                "date": str(
                    row.get("date", "")
                ),

                "registered_domain": registered_domain

            }

            counts[label] += 1

    print("\nSHARD PROCESSING SUMMARY")
    print("=" * 60)

    print("Rows scanned:", scanned)

    print("Unique phishing domains:", counts["phish"])

    print("Unique benign domains:", counts["benign"])

    print(
        "Conflicting domains removed:",
        len(conflicting_domains)
    )

    return pd.DataFrame(
        list(records_by_domain.values())
    )


# ==========================================
# MAIN
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------
    # 1. BUILD DOMAIN EXCLUSION LIST
    # --------------------------------------

    print("PREPARING DOMAIN EXCLUSIONS...")

    uci_domains = get_uci_domains()

    phishtank_domains = (
        get_previous_phishtank_domains()
    )

    excluded_domains = (
        uci_domains | phishtank_domains
    )

    print(
        "\nTotal excluded domains:",
        len(excluded_domains)
    )

    # --------------------------------------
    # 2. DOWNLOAD ONE FILE
    # --------------------------------------

    file_path = download_small_shard()

    # --------------------------------------
    # 3. PROCESS SELECTED COLUMNS
    # --------------------------------------

    raw = read_and_filter_shard(
        file_path,
        excluded_domains
    )

    if raw.empty:

        raise ValueError(
            "No usable records found in the first shard."
        )

    # --------------------------------------
    # 4. MAP LABELS
    # --------------------------------------

    raw["label"] = raw["original_label"].map({
        "phish": 0,
        "benign": 1
    })

    print("\nAVAILABLE RECORDS")
    print("=" * 60)

    print(
        raw["label"]
        .value_counts()
        .sort_index()
    )

    phishing_count = int(
        (raw["label"] == 0).sum()
    )

    benign_count = int(
        (raw["label"] == 1).sum()
    )

    sample_count = min(
        MAX_PER_CLASS,
        phishing_count,
        benign_count
    )

    if sample_count < MIN_PER_CLASS:

        print("\nINSUFFICIENT RECORDS IN FIRST SHARD.")

        print(
            f"Phishing available: {phishing_count}"
        )

        print(
            f"Benign available: {benign_count}"
        )

        print(
            "\nWe need at least "
            f"{MIN_PER_CLASS} per class."
        )

        print(
            "No validation dataset was created."
        )

        return

    # --------------------------------------
    # 5. CREATE BALANCED SAMPLE
    # --------------------------------------

    print("\nCREATING BALANCED VALIDATION SAMPLE...")

    phishing = raw[
        raw["label"] == 0
    ].sample(
        n=sample_count,
        random_state=42
    )

    benign = raw[
        raw["label"] == 1
    ].sample(
        n=sample_count,
        random_state=42
    )

    validation = pd.concat(
        [phishing, benign],
        ignore_index=True
    )

    validation = validation.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    validation["source"] = "PhreshPhish_test"

    validation = validation[
        [
            "url",
            "label",
            "source",
            "date",
            "registered_domain"
        ]
    ]

    # --------------------------------------
    # 6. SAVE VALIDATION DATA
    # --------------------------------------

    output_path = (
        OUTPUT_DIR
        / "phreshphish_external_test.csv"
    )

    validation.to_csv(
        output_path,
        index=False
    )

    # --------------------------------------
    # 7. SAVE METADATA
    # --------------------------------------

    metadata = {

        "dataset": DATASET_REPO,

        "revision": DATASET_REVISION,

        "split": "test",

        "parquet_file": PARQUET_FILE,

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "sample_per_class": sample_count,

        "phishing_label": 0,

        "benign_label": 1,

        "uci_domain_overlap_removed": True,

        "previous_phishtank_domain_overlap_removed": True,

        "one_url_per_registered_domain": True,

        "conflicting_domains_removed": True,

        "html_used": False,

        "total_records": len(validation),

        "license": "CC-BY-4.0",

        "dataset_reference": (
            "https://huggingface.co/datasets/"
            "phreshphish/phreshphish"
        )

    }

    metadata_path = (
        OUTPUT_DIR
        / "phreshphish_validation_metadata.json"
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

    # --------------------------------------
    # 8. FINAL SUMMARY
    # --------------------------------------

    print("\nVALIDATION DATASET CREATED")
    print("=" * 60)

    print("Phishing URLs:", sample_count)

    print("Benign URLs:", sample_count)

    print("Total records:", len(validation))

    print("\nLabel distribution:")

    print(
        validation["label"]
        .value_counts()
        .sort_index()
    )

    print("\nSample URLs:")

    for url in validation["url"].head(5):
        print(url)

    print("\nSAVED FILE:")
    print(output_path)

    print("\nMETADATA:")
    print(metadata_path)

    print("\nPREPARATION COMPLETE")


if __name__ == "__main__":
    main()
