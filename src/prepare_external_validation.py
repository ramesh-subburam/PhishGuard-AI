
import os
import json
from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlsplit

import pandas as pd
import requests
import tldextract

from src.data_loader import load_dataset


# ==========================================
# CONFIGURATION
# ==========================================

MAX_SAMPLES = 5000

TRANCO_LIST_ID = "8PN5V"

TRANCO_URL = (
    f"https://tranco-list.eu/download/"
    f"{TRANCO_LIST_ID}/1000000"
)

PHISHTANK_APP_KEY = os.getenv(
    "PHISHTANK_APP_KEY", ""
).strip()

if PHISHTANK_APP_KEY:
    PHISHTANK_URL = (
        "https://data.phishtank.com/data/"
        f"{PHISHTANK_APP_KEY}/online-valid.csv"
    )
else:
    PHISHTANK_URL = (
        "https://data.phishtank.com/data/online-valid.csv"
    )

HEADERS = {
    "User-Agent": "PhishGuard-AI research validation script"
}

BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = BASE_DIR / "data" / "external"


# ==========================================
# REGISTERED DOMAIN EXTRACTION
# ==========================================

def get_registered_domain(value):

    if not isinstance(value, str):
        return ""

    value = value.strip().lower()

    if not value:
        return ""

    if "://" in value:
        parsed = urlsplit(value)
    else:
        parsed = urlsplit("//" + value)

    hostname = parsed.hostname

    if not hostname:
        return ""

    extracted = tldextract.extract(hostname)

    if extracted.domain and extracted.suffix:
        return (
            f"{extracted.domain}."
            f"{extracted.suffix}"
        )

    return ""


# ==========================================
# DOWNLOAD PHISHTANK DATA
# ==========================================

def download_phishtank():

    print("\nDOWNLOADING PHISHTANK DATA...")

    response = requests.get(
        PHISHTANK_URL,
        headers=HEADERS,
        timeout=120
    )

    response.raise_for_status()

    df = pd.read_csv(BytesIO(response.content))

    required_columns = {
        "url",
        "verified",
        "online",
        "verification_time"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Unexpected PhishTank CSV format. "
            f"Columns found: {list(df.columns)}"
        )

    df["url"] = df["url"].astype(str).str.strip()

    df = df[
        (df["verified"].astype(str).str.lower() == "yes")
        &
        (df["online"].astype(str).str.lower() == "yes")
    ].copy()

    df["verification_time"] = pd.to_datetime(
        df["verification_time"],
        errors="coerce",
        utc=True
    )

    df["registered_domain"] = df["url"].apply(
        get_registered_domain
    )

    df = df[
        (df["registered_domain"] != "")
        &
        (df["url"] != "")
    ].copy()

    df = df.sort_values(
        "verification_time",
        ascending=False,
        na_position="last"
    )

    print("Verified online records:", len(df))

    return df


# ==========================================
# DOWNLOAD TRANCO DATA
# ==========================================

def download_tranco():

    print("\nDOWNLOADING TRANCO DATA...")

    response = requests.get(
        TRANCO_URL,
        headers=HEADERS,
        timeout=180
    )

    response.raise_for_status()

    df = pd.read_csv(
        BytesIO(response.content),
        header=None,
        names=["rank", "domain"]
    )

    df["rank"] = pd.to_numeric(
        df["rank"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["rank", "domain"]
    ).copy()

    df["domain"] = (
        df["domain"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["registered_domain"] = df["domain"].apply(
        get_registered_domain
    )

    df = df[
        df["registered_domain"] != ""
    ].copy()

    df = df.drop_duplicates(
        subset=["registered_domain"]
    )

    print("Tranco domains:", len(df))

    return df


# ==========================================
# MAIN
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------
    # 1. LOAD ORIGINAL UCI DOMAINS
    # --------------------------------------

    print("LOADING ORIGINAL UCI DATASET...")

    X, y = load_dataset()

    uci_domains = set(
        X["Domain"]
        .astype(str)
        .apply(get_registered_domain)
    )

    uci_domains.discard("")

    print(
        "UCI registered domains:",
        len(uci_domains)
    )

    # --------------------------------------
    # 2. DOWNLOAD EXTERNAL SOURCES
    # --------------------------------------

    phish = download_phishtank()

    tranco = download_tranco()

    # --------------------------------------
    # 3. REMOVE UCI OVERLAP
    # --------------------------------------

    print("\nREMOVING DATASET OVERLAP...")

    original_phish_count = len(phish)

    phish = phish[
        ~phish["registered_domain"].isin(uci_domains)
    ].copy()

    print(
        "Phishing records removed due to UCI overlap:",
        original_phish_count - len(phish)
    )

    # One phishing URL per registered domain
    phish = phish.drop_duplicates(
        subset=["registered_domain"]
    )

    phishing_domains = set(
        phish["registered_domain"]
    )

    # --------------------------------------
    # 4. PREPARE LIKELY LEGITIMATE DOMAINS
    # --------------------------------------

    original_tranco_count = len(tranco)

    tranco = tranco[
        ~tranco["registered_domain"].isin(uci_domains)
    ].copy()

    tranco = tranco[
        ~tranco["registered_domain"].isin(phishing_domains)
    ].copy()

    print(
        "Tranco domains removed due to UCI/phishing overlap:",
        original_tranco_count - len(tranco)
    )

    # --------------------------------------
    # 5. SELECT EXTERNAL SAMPLES
    # --------------------------------------

    phish = phish.drop_duplicates(
        subset=["registered_domain"]
    )

    sample_count = min(
        MAX_SAMPLES,
        len(phish),
        len(tranco)
    )

    if sample_count < 500:
        raise ValueError(
            "Insufficient independent external samples. "
            f"Available balanced sample count: {sample_count}. "
            "Check the feed downloads and overlap filters."
        )

    selected_phish = phish.head(
        sample_count
    ).copy()

    selected_tranco = tranco.sample(
        n=sample_count,
        random_state=42
    ).copy()

    # --------------------------------------
    # 6. CREATE LABELED DATAFRAMES
    # --------------------------------------

    phishing_data = pd.DataFrame({
        "url": selected_phish["url"],
        "label": 0,
        "source": "PhishTank_verified_online"
    })

    legitimate_data = pd.DataFrame({
        "url": (
            "https://"
            + selected_tranco["domain"]
            + "/"
        ),
        "label": 1,
        "source": "Tranco_likely_benign_proxy"
    })

    # --------------------------------------
    # 7. COMBINE AND SHUFFLE
    # --------------------------------------

    validation = pd.concat(
        [
            phishing_data,
            legitimate_data
        ],
        ignore_index=True
    )

    validation = validation.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    # --------------------------------------
    # 8. SAVE DATA
    # --------------------------------------

    validation_path = (
        OUTPUT_DIR / "external_validation.csv"
    )

    phishing_path = (
        OUTPUT_DIR / "external_phishing.csv"
    )

    legitimate_path = (
        OUTPUT_DIR / "external_likely_legitimate.csv"
    )

    validation.to_csv(
        validation_path,
        index=False
    )

    phishing_data.to_csv(
        phishing_path,
        index=False
    )

    legitimate_data.to_csv(
        legitimate_path,
        index=False
    )

    # --------------------------------------
    # 9. SAVE SOURCE METADATA
    # --------------------------------------

    metadata = {
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "phishtank_source": PHISHTANK_URL,

        "tranco_list_id": TRANCO_LIST_ID,

        "tranco_generated_on": "2026-12-06",

        "uci_overlap_removed": True,

        "phishing_samples": len(phishing_data),

        "likely_legitimate_samples": len(
            legitimate_data
        ),

        "total_samples": len(validation),

        "labels": {
            "0": "Phishing",
            "1": "Likely legitimate proxy"
        },

        "warning": (
            "Tranco domains are popularity-ranked domains, "
            "not individually verified benign URLs. "
            "Their root URLs are constructed for testing."
        )
    }

    with open(
        OUTPUT_DIR / "external_validation_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # --------------------------------------
    # 10. SUMMARY
    # --------------------------------------

    print("\nEXTERNAL DATASET CREATED")
    print("=" * 60)

    print("Phishing URLs:", len(phishing_data))

    print(
        "Likely legitimate URLs:",
        len(legitimate_data)
    )

    print("Total records:", len(validation))

    print("\nLabel distribution:")

    print(
        validation["label"]
        .value_counts()
        .sort_index()
    )

    print("\nSAVED FILES")

    print(validation_path)
    print(phishing_path)
    print(legitimate_path)

    print("\nDATA PREPARATION COMPLETE")


if __name__ == "__main__":
    main()
