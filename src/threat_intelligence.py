
import json
import pandas as pd

from pathlib import Path
from functools import lru_cache
from urllib.parse import urlsplit, urlunsplit


# ==========================================
# FILE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

FEED_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "external_phishing.csv"
)

METADATA_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "external_validation_metadata.json"
)


# ==========================================
# URL NORMALIZATION
# ==========================================

def normalize_url(url):
    """
    Normalize a URL for conservative exact matching.

    - Lowercase scheme and hostname.
    - Remove default ports.
    - Remove URL fragments.
    - Preserve path and query string.
    - Do not remove www.
    - Do not perform domain-wide matching.
    """

    if not isinstance(url, str) or not url.strip():
        return None

    try:

        parsed = urlsplit(url.strip())

        scheme = parsed.scheme.lower()

        if scheme not in {"http", "https"}:
            return None

        hostname = parsed.hostname

        if not hostname:
            return None

        hostname = hostname.lower().rstrip(".")

        port = parsed.port

        # Remove default ports
        if (
            (scheme == "http" and port == 80)
            or
            (scheme == "https" and port == 443)
        ):
            port = None

        # Handle IPv6 hostnames
        if ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"

        netloc = hostname

        if port is not None:
            netloc = f"{netloc}:{port}"

        path = parsed.path or "/"

        normalized = urlunsplit((
            scheme,
            netloc,
            path,
            parsed.query,
            ""
        ))

        return normalized

    except (ValueError, AttributeError):
        return None


# ==========================================
# LOAD SNAPSHOT METADATA
# ==========================================

def get_snapshot_timestamp():

    if not METADATA_PATH.exists():
        return "Unknown"

    try:

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        # This is when our local snapshot dataset
        # was prepared, not a guaranteed feed refresh time.
        return metadata.get(
            "created_utc",
            "Unknown"
        )

    except (OSError, json.JSONDecodeError):
        return "Unknown"


# ==========================================
# LOAD PHISHTANK SNAPSHOT
# ==========================================

@lru_cache(maxsize=2)
def load_phishtank_snapshot():

    if not FEED_PATH.exists():

        return {
            "available": False,
            "urls": {},
            "record_count": 0,
            "snapshot_timestamp": "Unknown",
            "error": "PhishTank snapshot file not found."
        }

    try:

        df = pd.read_csv(
            FEED_PATH,
            usecols=["url"]
        )

        url_index = {}

        for original_url in df["url"].dropna():

            normalized = normalize_url(
                str(original_url)
            )

            if normalized:
                url_index[normalized] = str(original_url)

        return {

            "available": True,

            "urls": url_index,

            "record_count": len(url_index),

            "snapshot_timestamp": (
                get_snapshot_timestamp()
            ),

            "error": None

        }

    except Exception as error:

        return {

            "available": False,

            "urls": {},

            "record_count": 0,

            "snapshot_timestamp": "Unknown",

            "error": str(error)

        }


# ==========================================
# CHECK URL AGAINST PHISHTANK
# ==========================================

def check_url_against_phishtank(url):

    normalized_url = normalize_url(url)

    snapshot = load_phishtank_snapshot()

    # --------------------------------------
    # FEED UNAVAILABLE
    # --------------------------------------

    if not snapshot["available"]:

        return {

            "available": False,

            "match": None,

            "status": "unavailable",

            "source": "PhishTank",

            "match_type": None,

            "matched_url": None,

            "record_count": 0,

            "snapshot_timestamp": "Unknown",

            "message": (
                "Threat-intelligence snapshot unavailable. "
                "No conclusion can be made."
            ),

            "error": snapshot["error"]

        }

    # --------------------------------------
    # INVALID URL
    # --------------------------------------

    if not normalized_url:

        return {

            "available": True,

            "match": None,

            "status": "invalid_url",

            "source": "PhishTank",

            "match_type": None,

            "matched_url": None,

            "record_count": snapshot["record_count"],

            "snapshot_timestamp": (
                snapshot["snapshot_timestamp"]
            ),

            "message": "URL could not be normalized.",

            "error": None

        }

    # --------------------------------------
    # EXACT MATCH
    # --------------------------------------

    matched_url = snapshot["urls"].get(
        normalized_url
    )

    if matched_url:

        return {

            "available": True,

            "match": True,

            "status": "listed",

            "source": "PhishTank verified-online snapshot",

            "match_type": "Exact normalized URL match",

            "matched_url": matched_url,

            "record_count": snapshot["record_count"],

            "snapshot_timestamp": (
                snapshot["snapshot_timestamp"]
            ),

            "message": (
                "This exact URL appears in the stored "
                "PhishTank verified-online snapshot."
            ),

            "error": None

        }

    # --------------------------------------
    # NO MATCH
    # --------------------------------------

    return {

        "available": True,

        "match": False,

        "status": "not_found",

        "source": "PhishTank verified-online snapshot",

        "match_type": None,

        "matched_url": None,

        "record_count": snapshot["record_count"],

        "snapshot_timestamp": (
            snapshot["snapshot_timestamp"]
        ),

        "message": (
            "No exact match was found in the stored "
            "PhishTank snapshot. This does not mean "
            "the URL is safe."
        ),

        "error": None

    }
