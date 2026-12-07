
import pandas as pd
import pytest

from src.preprocessing import (
    URL_ONLY_FEATURES,
    REDUCED_URL_FEATURES,
    select_url_features,
    select_reduced_url_features,
    get_registered_domain,
    get_evaluation_group,
)


def create_feature_dataframe():
    """Create a small DataFrame containing all expected features."""
    return pd.DataFrame([
        {
            feature: index
            for index, feature in enumerate(URL_ONLY_FEATURES)
        }
    ])


# ==========================================
# FEATURE SELECTION TESTS
# ==========================================

def test_select_url_features():
    df = create_feature_dataframe()

    result = select_url_features(df)

    assert result.columns.tolist() == URL_ONLY_FEATURES
    assert result.shape == (1, len(URL_ONLY_FEATURES))


def test_select_reduced_url_features():
    df = create_feature_dataframe()

    result = select_reduced_url_features(df)

    assert result.columns.tolist() == REDUCED_URL_FEATURES
    assert result.shape == (1, len(REDUCED_URL_FEATURES))


def test_select_url_features_rejects_missing_columns():
    df = pd.DataFrame({"URLLength": [20]})

    with pytest.raises(ValueError, match="Missing required features"):
        select_url_features(df)


def test_select_reduced_features_rejects_missing_columns():
    df = pd.DataFrame({"URLLength": [20]})

    with pytest.raises(ValueError, match="Missing required features"):
        select_reduced_url_features(df)


# ==========================================
# REGISTERED DOMAIN TESTS
# ==========================================

@pytest.mark.parametrize(
    "domain, expected",
    [
        ("www.google.com", "google.com"),
        ("login.example.co.uk", "example.co.uk"),
        ("a.b.example.org", "example.org"),
    ],
)
def test_get_registered_domain(domain, expected):
    assert get_registered_domain(domain) == expected


# ==========================================
# EVALUATION GROUP TESTS
# ==========================================

def test_ordinary_subdomains_share_evaluation_group():
    first = get_evaluation_group("login.example.com")
    second = get_evaluation_group("shop.example.com")

    assert first == second == "example.com"


def test_shared_hosting_uses_individual_hostname():
    first = get_evaluation_group("service-mitld.firebaseapp.com")
    second = get_evaluation_group("another.firebaseapp.com")

    assert first == "service-mitld.firebaseapp.com"
    assert second == "another.firebaseapp.com"
    assert first != second


def test_evaluation_group_normalizes_hostname():
    result = get_evaluation_group("WWW.Google.COM.")

    assert result == "google.com"
