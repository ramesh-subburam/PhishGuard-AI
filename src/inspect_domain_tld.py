
from src.data_loader import load_dataset

X, y = load_dataset()

samples = X.sample(n=15, random_state=42)

for _, row in samples.iterrows():
    print("\n" + "=" * 65)

    print("URL:", row["URL"])
    print("DOMAIN:", row["Domain"])
    print("TLD:", row["TLD"])

    print("Domain length:", row["DomainLength"])
    print("TLD length:", row["TLDLength"])
    print("Subdomains:", row["NoOfSubDomain"])

    print("Letters:", row["NoOfLettersInURL"])
    print("Digits:", row["NoOfDegitsInURL"])
    print("Special characters:", row["NoOfOtherSpecialCharsInURL"])

    print("Letter ratio:", row["LetterRatioInURL"])
    print("Special ratio:", row["SpacialCharRatioInURL"])
