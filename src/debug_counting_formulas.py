
import re
from src.data_loader import load_dataset

X, y = load_dataset()

samples = X.sample(n=10, random_state=42)

for _, row in samples.iterrows():
    url = row["URL"]
    domain = row["Domain"]

    # Candidate URL representations
    no_scheme = re.sub(
        r"^https?://", "", url, flags=re.I
    )

    no_www = re.sub(
        r"^www\.", "", no_scheme, flags=re.I
    )

    no_tld = domain.rsplit(".", 1)[0]

    print("\n" + "=" * 65)
    print("URL:", repr(url))
    print("Python length:", len(url))
    print("Dataset URLLength:", row["URLLength"])

    print("\nLETTER COUNTS")
    for name, value in [
        ("Original URL", url),
        ("Without scheme", no_scheme),
        ("Without scheme and www", no_www),
        ("Domain", domain),
        ("Domain without final TLD", no_tld),
    ]:
        print(
            name,
            "length:", len(value),
            "letters:", sum(c.isalpha() for c in value),
            "digits:", sum(c.isdigit() for c in value),
            "punctuation:", sum(c in ".,;:!?-_@#$%&*+=/\\~^()[]{}<>" for c in value),
        )

    print("\nDATASET VALUES")
    for feature in [
        "NoOfLettersInURL",
        "NoOfDegitsInURL",
        "NoOfOtherSpecialCharsInURL",
        "LetterRatioInURL",
        "DegitRatioInURL",
        "SpacialCharRatioInURL",
    ]:
        print(feature, "=", row[feature])
