from src.url_feature_extractor import extract_url_features


test_urls = [
    "https://www.google.com",
    "http://example.com/login",
    "https://192.168.1.1/account",
    "https://paypal-security.example.com/verify?id=123",
    "https://onlinequranteaching.com/public/test123",
]

for url in test_urls:
    print("\n" + "=" * 65)
    print("URL:", url)

    features = extract_url_features(url)

    for name, value in features.items():
        print(f"{name:32}: {value}")

    print("Total features:", len(features))