
import pandas as pd

from pathlib import Path

from src.threat_intelligence import (
    check_url_against_phishtank
)


BASE_DIR = Path(__file__).resolve().parents[1]

FEED_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "external_phishing.csv"
)


def display_result(result):

    print("\nTHREAT INTELLIGENCE RESULT")
    print("=" * 60)

    print("Available:", result["available"])

    print("Status:", result["status"])

    print("Match:", result["match"])

    print("Source:", result["source"])

    print("Match type:", result["match_type"])

    print("Snapshot records:", result["record_count"])

    print(
        "Snapshot prepared:",
        result["snapshot_timestamp"]
    )

    print("Message:", result["message"])


def main():

    print("LOADING PHISHTANK SNAPSHOT...")

    if not FEED_PATH.exists():

        raise FileNotFoundError(FEED_PATH)

    feed = pd.read_csv(FEED_PATH)

    if feed.empty:
        raise ValueError("PhishTank snapshot is empty.")

    # ==========================================
    # TEST 1: KNOWN PHISHTANK ENTRY
    # ==========================================

    known_url = str(
        feed.iloc[0]["url"]
    )

    print("\nTEST 1: KNOWN PHISHTANK URL")

    print("URL:", known_url)

    result_known = check_url_against_phishtank(
        known_url
    )

    display_result(result_known)

    if result_known["match"] is not True:

        raise AssertionError(
            "Known feed URL did not match."
        )

    print("\nKNOWN URL TEST PASSED.")

    # ==========================================
    # TEST 2: RESERVED EXAMPLE DOMAIN
    # ==========================================

    example_url = "https://example.com/"

    print("\nTEST 2: NON-LISTED TEST URL")

    print("URL:", example_url)

    result_example = check_url_against_phishtank(
        example_url
    )

    display_result(result_example)

    if result_example["match"] is not False:

        raise AssertionError(
            "Expected no exact match for example.com."
        )

    print("\nNO-MATCH TEST PASSED.")

    # ==========================================
    # TEST 3: URL NORMALIZATION
    # ==========================================

    print("\nTEST 3: URL NORMALIZATION")

    from src.threat_intelligence import normalize_url

    test_cases = [
        (
            "HTTPS://EXAMPLE.COM:443/",
            "https://example.com/"
        ),
        (
            "http://example.com:80/",
            "http://example.com/"
        ),
        (
            "https://example.com/page#section",
            "https://example.com/page"
        )
    ]

    for original, expected in test_cases:

        actual = normalize_url(original)

        print(original)
        print("Normalized:", actual)

        if actual != expected:

            raise AssertionError(
                f"Normalization failed for {original}"
            )

    print("\nNORMALIZATION TEST PASSED.")

    # ==========================================
    # COMPLETE
    # ==========================================

    print("\nALL THREAT INTELLIGENCE TESTS PASSED.")


if __name__ == "__main__":
    main()
