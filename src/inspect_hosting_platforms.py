import pandas as pd

from src.data_loader import load_dataset
from src.preprocessing import SHARED_HOSTING_DOMAINS
import tldextract


def get_registered_domain(domain):
    extracted = tldextract.extract(str(domain).strip().lower())

    if extracted.domain and extracted.suffix:
        return f"{extracted.domain}.{extracted.suffix}"

    return str(domain).strip().lower()


def main():
    print("\nLOADING DATASET...")

    X, y = load_dataset()

    df = pd.DataFrame({
        "Domain": X["Domain"].astype(str),
        "label": y["label"].values,
    })

    # Normalize hostnames
    df["hostname"] = (
        df["Domain"]
        .str.strip()
        .str.lower()
        .str.rstrip(".")
        .str.removeprefix("www.")
    )

    df["registered_domain"] = df["hostname"].apply(
        get_registered_domain
    )

    # Keep only records belonging to known shared-hosting platforms
    hosted = df[
        df["registered_domain"].isin(SHARED_HOSTING_DOMAINS)
    ].copy()

    print("\nSHARED HOSTING PLATFORM SUMMARY")
    print("===============================")

    summary = (
        hosted.groupby("registered_domain")
        .agg(
            total_records=("label", "size"),
            phishing=("label", lambda s: (s == 0).sum()),
            legitimate=("label", lambda s: (s == 1).sum()),
            unique_hostnames=("hostname", "nunique"),
        )
        .sort_values("total_records", ascending=False)
    )

    print(summary.to_string())

    print("\nINDIVIDUAL HOSTNAME SUMMARY")
    print("===========================")

    hostname_summary = (
        hosted.groupby(["registered_domain", "hostname"])
        .agg(
            total_records=("label", "size"),
            phishing=("label", lambda s: (s == 0).sum()),
            legitimate=("label", lambda s: (s == 1).sum()),
        )
        .sort_values("total_records", ascending=False)
    )

    print(hostname_summary.head(40).to_string())

    print("\nTOTAL SHARED-HOSTING RECORDS:", len(hosted))
    print("TOTAL UNIQUE HOSTNAMES:", hosted["hostname"].nunique())


if __name__ == "__main__":
    main()