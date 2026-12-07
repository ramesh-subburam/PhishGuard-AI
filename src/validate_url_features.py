
from src.data_loader import load_dataset


def count_characters(value):
    letters = sum(char.isalpha() for char in value)
    digits = sum(char.isdigit() for char in value)
    special = sum(not char.isalnum() for char in value)

    return letters, digits, special


def main():
    print("LOADING DATASET...")

    X, y = load_dataset()

    # Use a larger sample to test the suspected pattern.
    samples = X.sample(n=min(1000, len(X)), random_state=42)

    results = {
        "URLLength (len(url) - 1)": 0,
        "Letters (hostname without www, final char removed)": 0,
        "Digits (hostname without www, final char removed)": 0,
        "Special chars (hostname without www, final char removed)": 0,
        "Letter ratio": 0,
        "Digit ratio": 0,
        "Special ratio": 0,
    }

    mismatches = []

    for _, row in samples.iterrows():
        url = str(row["URL"])
        domain = str(row["Domain"])

        # Candidate transformation based on the 10-row inspection.
        candidate = domain.lower().removeprefix("www.")[:-1]

        letters, digits, special = count_characters(candidate)

        # Candidate URL length rule.
        candidate_url_length = max(len(url) - 1, 1)

        checks = {
            "URLLength (len(url) - 1)": (
                candidate_url_length == row["URLLength"]
            ),
            "Letters (hostname without www, final char removed)": (
                letters == row["NoOfLettersInURL"]
            ),
            "Digits (hostname without www, final char removed)": (
                digits == row["NoOfDegitsInURL"]
            ),
            "Special chars (hostname without www, final char removed)": (
                special == row["NoOfOtherSpecialCharsInURL"]
            ),
            "Letter ratio": (
                round(letters / row["URLLength"], 3)
                == row["LetterRatioInURL"]
            ),
            "Digit ratio": (
                round(digits / row["URLLength"], 3)
                == row["DegitRatioInURL"]
            ),
            "Special ratio": (
                round(special / row["URLLength"], 3)
                == row["SpacialCharRatioInURL"]
            ),
        }

        for name, passed in checks.items():
            if passed:
                results[name] += 1

        if not all(checks.values()) and len(mismatches) < 15:
            mismatches.append({
                "URL": url,
                "Domain": domain,
                "Candidate": candidate,
                "Candidate counts": (letters, digits, special),
                "Dataset counts": (
                    row["NoOfLettersInURL"],
                    row["NoOfDegitsInURL"],
                    row["NoOfOtherSpecialCharsInURL"],
                ),
                "Candidate URLLength": candidate_url_length,
                "Dataset URLLength": row["URLLength"],
                "Failed checks": [
                    name for name, passed in checks.items() if not passed
                ],
            })

    print("\nVALIDATION RESULTS")
    print("=" * 75)
    print(f"Records tested: {len(samples)}")

    for name, matches in results.items():
        percentage = matches / len(samples) * 100

        print(
            f"{name:65} "
            f"{matches:4}/{len(samples)} "
            f"({percentage:.2f}%)"
        )

    print("\nFIRST 15 MISMATCHES")
    print("=" * 75)

    if not mismatches:
        print("No mismatches found.")
    else:
        for item in mismatches:
            print("\nURL:", item["URL"])
            print("Domain:", item["Domain"])
            print("Candidate:", item["Candidate"])
            print("Candidate counts:", item["Candidate counts"])
            print("Dataset counts:", item["Dataset counts"])
            print("Candidate URLLength:", item["Candidate URLLength"])
            print("Dataset URLLength:", item["Dataset URLLength"])
            print("Failed checks:", item["Failed checks"])

    print("\nVALIDATION COMPLETE")


if __name__ == "__main__":
    main()
