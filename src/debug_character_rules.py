
import re
from src.data_loader import load_dataset

X, y = load_dataset()

samples = X.sample(n=10, random_state=42)

for _, row in samples.iterrows():
    url = row["URL"]
    domain = row["Domain"]

    # Remove www. for comparison
    clean_domain = (
        domain[4:] if domain.startswith("www.") else domain
    )

    # Remove protocol and www. from URL
    clean_url = re.sub(r"^https?://", "", url, flags=re.I)
    clean_url = re.sub(r"^www\.", "", clean_url, flags=re.I)

    print("\n" + "=" * 65)
    print("URL:", url)
    print("Domain:", domain)
    print("Clean domain:", clean_domain)

    print("\nLETTER COUNT CANDIDATES")
    print("Dataset:", row["NoOfLettersInURL"])
    print("Full domain:", sum(c.isalpha() for c in domain))
    print("Without www:", sum(c.isalpha() for c in clean_domain))
    print("Clean URL:", sum(c.isalpha() for c in clean_url))

    print("\nSPECIAL CHARACTER CANDIDATES")
    print("Dataset:", row["NoOfOtherSpecialCharsInURL"])
    print("Full domain:", sum(not c.isalnum() for c in domain))
    print("Without www:", sum(not c.isalnum() for c in clean_domain))

    print("\nRATIOS")
    print("Dataset letter ratio:", row["LetterRatioInURL"])
    print("Dataset special ratio:", row["SpacialCharRatioInURL"])
