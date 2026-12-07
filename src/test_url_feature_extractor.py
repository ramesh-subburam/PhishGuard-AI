
from pprint import pprint

from src.url_feature_extractor import extract_url_features


test_urls = [
    "https://www.google.com",
    "http://example.com/login?id=123",
    "https://login.example.co.uk/account/verify?user=123&code=456",
]

for url in test_urls:
    print("\nURL:", url)
    print("-" * 60)

    features = extract_url_features(url)
    pprint(features)
