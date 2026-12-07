
import pandas as pd
from src.data_loader import load_dataset

X, y = load_dataset()

# Combine features and target for analysis.
df = X.copy()
df["label"] = y["label"]

suspicious_features = [
    "URLSimilarityIndex",
    "TLDLegitimateProb",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
]

print("AVERAGE FEATURE VALUES BY CLASS")
print("(1 = Legitimate, 0 = Phishing)\n")

print(
    df.groupby("label")[suspicious_features]
    .mean()
    .T
    .to_string()
)

print("\nCORRELATION WITH TARGET")

numeric_df = df.select_dtypes(include="number")

correlations = (
    numeric_df.corr()["label"]
    .drop("label")
    .sort_values(key=abs, ascending=False)
)

print(correlations.head(15).to_string())
