
import json
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlsplit

import pandas as pd
import tldextract

from datasets import load_dataset

from src.data_loader import load_dataset as load_uci_dataset


# ==========================================
# CONFIGURATION
# ==========================================

DATASET_NAME = "phreshphish/phreshphish"

MAX_PER_CLASS = 5000

# Smaller buffer for faster startup
SHUFFLE_BUFFER_SIZE = 2000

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
# LOAD UCI REGISTERED DOMAINS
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

        print("\nNo previous PhishTank file found.")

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
# STREAM PHRESHPhish TEST DATA
# ==========================================

def download_test_urls(excluded_domains):

    print("\nCONNECTING TO PHRESHPhish...")

    dataset = load_dataset(
        DATASET_NAME,
        split="test",
        streaming=True
    )

    # Only retrieve the fields we need.
    # HTML is intentionally excluded.
    dataset = dataset.select_columns([
        "url",
        "label",
        "date"
    ])

    # Use a smaller buffer to reduce startup delay.
    dataset = dataset.shuffle(
        seed=42,
        buffer_size=SHUFFLE_BUFFER_SIZE
    )

    print("Streaming test records...")
    print("HTML content will not be used.")
    print(
        f"Target: {MAX_PER_CLASS:,} unique domains per class."
    )

    # Store one URL per registered domain.
    records_by_domain = {}

    # Avoid retaining domains with conflicting labels.
    conflicting_domains = set()

    counts = {
        "phish": 0,
        "benign": 0
    }

    scanned = 0

    for row in dataset:

        scanned += 1

        # Progress display
        if scanned % 1000 == 0:

            print(
                f"Scanned: {scanned:,} | "
                f"Phishing: {counts['phish']:,} | "
                f"Benign: {counts['benign']:,}"
            )

        # --------------------------------------
        # READ URL AND LABEL
        # --------------------------------------

        url = row.get("url")

        label = str(
            row.get("label", "")
        ).strip().lower()

        if not isinstance(url, str) or not url.strip():
            continue

        if label not in {"phish", "benign"}:
            continue

        # --------------------------------------
        # EXTRACT REGISTERED DOMAIN
        # --------------------------------------

        registered_domain = get_registered_domain(url)

        if not registered_domain:
            continue

        # --------------------------------------
        # REMOVE PREVIOUSLY USED DOMAINS
        # --------------------------------------

        if registered_domain in excluded_domains:
            continue

        if registered_domain in conflicting_domains:
            continue

        # --------------------------------------
        # ONE URL PER REGISTERED DOMAIN
        # --------------------------------------

        if registered_domain in records_by_domain:

            existing_label = records_by_domain[
                registered_domain
            ]["original_label"]

            # If a domain has conflicting labels,
            # remove it from the sample.
            if existing_label != label:

                del records_by_domain[
                    registered_domain
                ]

                counts[existing_label] -= 1

                conflicting_domains.add(
                    registered_domain
                )

            continue

        # --------------------------------------
        # STORE UNIQUE RECORD
        # --------------------------------------

        records_by_domain[registered_domain] = {

            "url": url.strip(),

            "original_label": label,

            "date": str(
                row.get("date", "")
            ),

            "registered_domain": registered_domain

        }

        counts[label] += 1

        # --------------------------------------
        # EARLY STOPPING
        # --------------------------------------

        if (
            counts["phish"] >= MAX_PER_CLASS
            and counts["benign"] >= MAX_PER_CLASS
        ):

            print("\nREQUIRED SAMPLE SIZE REACHED.")

            break

    # ==========================================
    # STREAMING SUMMARY
    # ==========================================

    print("\nSTREAMING SUMMARY")
    print("=" * 60)

    print("Records scanned:", scanned)

    print(
        "Unique phishing domains:",
        counts["phish"]
    )

    print(
        "Unique benign domains:",
        counts["benign"]
    )

    print(
        "Conflicting domains encountered:",
        len(conflicting_domains)
    )

    records = pd.DataFrame(
        list(records_by_domain.values())
    )

    return records


# ==========================================
# MAIN
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------
    # 1. GET EXCLUDED DOMAINS
    # --------------------------------------

    print("PREPARING DOMAIN EXCLUSIONS...")

    uci_domains = get_uci_domains()

    previous_phishtank_domains = (
        get_previous_phishtank_domains()
    )

    excluded_domains = (
        uci_domains | previous_phishtank_domains
    )

    print(
        "\nTotal excluded registered domains:",
        len(excluded_domains)
    )

    # --------------------------------------
    # 2. STREAM EXTERNAL DATA
    # --------------------------------------

    raw = download_test_urls(
        excluded_domains
    )

    if raw.empty:

        raise ValueError(
            "No valid external URLs were collected."
        )

    # --------------------------------------
    # 3. MAP LABELS
    # --------------------------------------

    print("\nMAPPING LABELS...")

    raw["label"] = raw["original_label"].map({
        "phish": 0,
        "benign": 1
    })

    raw = raw.dropna(
        subset=["label"]
    ).copy()

    raw["label"] = raw["label"].astype(int)

    # --------------------------------------
    # 4. CHECK CLASS COUNTS
    # --------------------------------------

    print("\nAVAILABLE EXTERNAL RECORDS")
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

    if sample_count < 500:

        raise ValueError(
            "Insufficient records after filtering.\n"
            f"Phishing: {phishing_count}\n"
            f"Benign: {benign_count}\n"
            f"Balanced sample available: {sample_count}\n"
            "Do not remove overlap filters just "
            "to increase the sample size."
        )

    # --------------------------------------
    # 5. SELECT BALANCED DATASET
    # --------------------------------------

    print("\nSELECTING BALANCED SAMPLE...")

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
        [
            phishing,
            benign
        ],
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
    # 6. SAVE VALIDATION DATASET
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

        "dataset": DATASET_NAME,

        "split": "test",

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "shuffle_seed": 42,

        "shuffle_buffer_size": SHUFFLE_BUFFER_SIZE,

        "maximum_per_class": MAX_PER_CLASS,

        "sample_per_class": sample_count,

        "phishing_label": 0,

        "benign_label": 1,

        "uci_domain_overlap_removed": True,

        "previous_phishtank_domain_overlap_removed": True,

        "conflicting_domains_removed_when_encountered": True,

        "one_url_per_registered_domain": True,

        "html_used": False,

        "total_records": len(validation),

        "license": "CC-BY-4.0",

        "dataset_reference": (
            "https://huggingface.co/datasets/"
            "phreshphish/phreshphish"
        ),

        "warning": (
            "Conflict checks cover records encountered "
            "in the streamed sample, not necessarily the "
            "entire source split."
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

    print("\nEXTERNAL VALIDATION DATASET CREATED")
    print("=" * 60)

    print(
        "Phishing URLs:",
        sample_count
    )

    print(
        "Benign URLs:",
        sample_count
    )

    print(
        "Total records:",
        len(validation)
    )

    print("\nLABEL DISTRIBUTION")

    print(
        validation["label"]
        .value_counts()
        .sort_index()
    )

    print("\nSAMPLE URLS")

    for url in validation["url"].head(5):
        print(url)

    print("\nSAVED FILE:")
    print(output_path)

    print("\nMETADATA:")
    print(metadata_path)

    print("\nPREPARATION COMPLETE")


if __name__ == "__main__":
    main()
