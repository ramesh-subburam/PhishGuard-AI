
from src.data_loader import load_dataset

X, y = load_dataset()

samples = X.sample(n=10, random_state=42)

for _, row in samples.iterrows():
    print("\n" + "=" * 60)

    print("URL:", row["URL"])
    print("DATASET DOMAIN:", row["Domain"])

    print("DOMAIN LETTERS:", sum(
        c.isalpha() for c in row["Domain"]
    ))

    print("DOMAIN DIGITS:", sum(
        c.isdigit() for c in row["Domain"]
    ))

    print("DOMAIN PUNCTUATION:", sum(
        c in ".,;:!?-_@#$%&*+=/\\~^()[]{}<>"
        for c in row["Domain"]
    ))

    print("EXPECTED LETTERS:", row["NoOfLettersInURL"])
    print("EXPECTED DIGITS:", row["NoOfDegitsInURL"])
    print("EXPECTED SPECIAL:", row["NoOfOtherSpecialCharsInURL"])
