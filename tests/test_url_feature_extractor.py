
import pytest

from src.preprocessing import REDUCED_URL_FEATURES
from src.url_feature_extractor import extract_url_features


def test_extractor_returns_exactly_15_expected_features():
    features = extract_url_features("https://www.google.com")

    assert len(features) == 15
    assert list(features.keys()) == REDUCED_URL_FEATURES


def test_https_url_features():
    features = extract_url_features("https://www.google.com")

    assert features["URLLength"] == 22
    assert features["DomainLength"] == 14
    assert features["IsDomainIP"] == 0
    assert features["TLDLength"] == 3
    assert features["NoOfSubDomain"] == 1
    assert features["NoOfLettersInURL"] == 17
    assert features["LetterRatioInURL"] == 0.773
    assert features["IsHTTPS"] == 1


def test_http_ip_address_detection():
    features = extract_url_features("http://192.168.1.1/login")

    assert features["IsDomainIP"] == 1
    assert features["IsHTTPS"] == 0
    assert features["TLDLength"] == 0
    assert features["NoOfSubDomain"] == 0


def test_url_without_scheme():
    features = extract_url_features("example.com/login")

    assert features["DomainLength"] == 11
    assert features["IsHTTPS"] == 0


def test_query_parameter_counting():
    url = "https://example.com/login?id=123&next=home"

    features = extract_url_features(url)

    assert features["NoOfEqualsInURL"] == 2
    assert features["NoOfQMarkInURL"] == 1
    assert features["NoOfAmpersandInURL"] == 1
    assert features["NoOfDegitsInURL"] == 3


def test_whitespace_is_stripped():
    normal = extract_url_features("https://example.com/")
    padded = extract_url_features("  https://example.com/  ")

    assert normal == padded


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_invalid_input_raises_value_error(url):
    with pytest.raises(ValueError):
        extract_url_features(url)


def test_url_without_hostname_raises_value_error():
    with pytest.raises(ValueError, match="Could not extract a hostname"):
        extract_url_features("https:///login")
