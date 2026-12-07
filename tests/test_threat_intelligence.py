
import pandas as pd
import pytest

import src.threat_intelligence as threat


@pytest.fixture
def isolated_snapshot(tmp_path, monkeypatch):
    """Redirect threat-intelligence files to a temporary directory."""
    feed_path = tmp_path / "external_phishing.csv"
    metadata_path = tmp_path / "metadata.json"

    monkeypatch.setattr(threat, "FEED_PATH", feed_path)
    monkeypatch.setattr(threat, "METADATA_PATH", metadata_path)

    threat.load_phishtank_snapshot.cache_clear()

    yield feed_path, metadata_path

    threat.load_phishtank_snapshot.cache_clear()


def create_snapshot(feed_path, metadata_path):
    """Create a small local test snapshot."""
    pd.DataFrame({
        "url": [
            "HTTPS://EXAMPLE.COM:443/login#section",
            "https://phishing.example/verify",
            "ftp://invalid.example/",
            None,
        ]
    }).to_csv(feed_path, index=False)

    metadata_path.write_text(
        '{"created_utc": "2026-12-07T10:00:00Z"}',
        encoding="utf-8",
    )


# ==========================================
# URL NORMALIZATION TESTS
# ==========================================

@pytest.mark.parametrize(
    "original, expected",
    [
        (
            "HTTPS://EXAMPLE.COM:443/",
            "https://example.com/",
        ),
        (
            "http://example.com:80/login",
            "http://example.com/login",
        ),
        (
            "https://example.com/login#section",
            "https://example.com/login",
        ),
        (
            "https://example.com:8443/login",
            "https://example.com:8443/login",
        ),
        (
            "https://example.com/a?id=123",
            "https://example.com/a?id=123",
        ),
        (
            "https://www.example.com/",
            "https://www.example.com/",
        ),
    ],
)
def test_normalize_url(original, expected):
    assert threat.normalize_url(original) == expected


@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        "   ",
        "ftp://example.com/",
        "javascript:alert(1)",
        "https:///missing-host",
        "https://example.com:invalid/",
    ],
)
def test_invalid_urls_return_none(url):
    assert threat.normalize_url(url) is None


def test_ipv6_address_is_normalized():
    result = threat.normalize_url(
        "https://[2001:db8::1]:443/login"
    )

    assert result == "https://[2001:db8::1]/login"


# ==========================================
# SNAPSHOT LOADING TESTS
# ==========================================

def test_missing_snapshot_is_unavailable(isolated_snapshot):
    snapshot = threat.load_phishtank_snapshot()

    assert snapshot["available"] is False
    assert snapshot["record_count"] == 0
    assert "not found" in snapshot["error"]


def test_snapshot_loads_and_normalizes_urls(isolated_snapshot):
    feed_path, metadata_path = isolated_snapshot

    create_snapshot(feed_path, metadata_path)

    snapshot = threat.load_phishtank_snapshot()

    assert snapshot["available"] is True
    assert snapshot["record_count"] == 2

    assert "https://example.com/login" in snapshot["urls"]
    assert "https://phishing.example/verify" in snapshot["urls"]

    assert snapshot["snapshot_timestamp"] == (
        "2026-12-07T10:00:00Z"
    )


def test_duplicate_normalized_urls_are_deduplicated(isolated_snapshot):
    feed_path, metadata_path = isolated_snapshot

    pd.DataFrame({
        "url": [
            "HTTPS://EXAMPLE.COM:443/login#section",
            "https://example.com/login",
        ]
    }).to_csv(feed_path, index=False)

    metadata_path.write_text(
        '{"created_utc": "2026-12-07"}',
        encoding="utf-8",
    )

    snapshot = threat.load_phishtank_snapshot()

    assert snapshot["available"] is True
    assert snapshot["record_count"] == 1


def test_invalid_feed_format_is_reported_as_unavailable(
    isolated_snapshot,
):
    feed_path, metadata_path = isolated_snapshot

    pd.DataFrame({
        "wrong_column": ["https://example.com/"]
    }).to_csv(feed_path, index=False)

    snapshot = threat.load_phishtank_snapshot()

    assert snapshot["available"] is False
    assert snapshot["record_count"] == 0
    assert snapshot["error"] is not None


# ==========================================
# THREAT LOOKUP TESTS
# ==========================================

def test_exact_url_match_is_detected(isolated_snapshot):
    feed_path, metadata_path = isolated_snapshot

    create_snapshot(feed_path, metadata_path)

    result = threat.check_url_against_phishtank(
        "https://example.com/login"
    )

    assert result["available"] is True
    assert result["match"] is True
    assert result["status"] == "listed"
    assert result["match_type"] == "Exact normalized URL match"


def test_normalized_url_match_is_detected(isolated_snapshot):
    feed_path, metadata_path = isolated_snapshot

    create_snapshot(feed_path, metadata_path)

    result = threat.check_url_against_phishtank(
        "HTTPS://EXAMPLE.COM:443/login#section"
    )

    assert result["match"] is True
    assert result["status"] == "listed"


def test_unlisted_url_returns_not_found(isolated_snapshot):
    feed_path, metadata_path = isolated_snapshot

    create_snapshot(feed_path, metadata_path)

    result = threat.check_url_against_phishtank(
        "https://example.com/different-page"
    )

    assert result["available"] is True
    assert result["match"] is False
    assert result["status"] == "not_found"
    assert "does not mean" in result["message"]


def test_www_is_not_removed_during_matching(isolated_snapshot):
    feed_path, metadata_path = isolated_snapshot

    create_snapshot(feed_path, metadata_path)

    result = threat.check_url_against_phishtank(
        "https://www.example.com/login"
    )

    assert result["match"] is False
    assert result["status"] == "not_found"


def test_invalid_url_returns_invalid_status(isolated_snapshot):
    feed_path, metadata_path = isolated_snapshot

    create_snapshot(feed_path, metadata_path)

    result = threat.check_url_against_phishtank(
        "ftp://example.com/file"
    )

    assert result["available"] is True
    assert result["match"] is None
    assert result["status"] == "invalid_url"


def test_unavailable_feed_does_not_claim_url_is_safe(
    isolated_snapshot,
):
    result = threat.check_url_against_phishtank(
        "https://example.com/"
    )

    assert result["available"] is False
    assert result["match"] is None
    assert result["status"] == "unavailable"
    assert result["error"] is not None


# ==========================================
# SNAPSHOT METADATA TESTS
# ==========================================

def test_missing_metadata_returns_unknown(isolated_snapshot):
    assert threat.get_snapshot_timestamp() == "Unknown"


def test_invalid_metadata_returns_unknown(isolated_snapshot):
    _, metadata_path = isolated_snapshot

    metadata_path.write_text(
        "not valid json",
        encoding="utf-8",
    )

    assert threat.get_snapshot_timestamp() == "Unknown"


def test_metadata_without_timestamp_returns_unknown(
    isolated_snapshot,
):
    _, metadata_path = isolated_snapshot

    metadata_path.write_text(
        '{"other_field": "value"}',
        encoding="utf-8",
    )

    assert threat.get_snapshot_timestamp() == "Unknown"
