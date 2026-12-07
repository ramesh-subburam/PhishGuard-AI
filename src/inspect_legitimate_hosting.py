from src.data_loader import load_dataset

X, y = load_dataset()

df = X.copy()
df["label"] = y["label"]

legitimate = df[
    (df["Domain"].str.endswith(".duckdns.org", na=False))
    & (df["label"] == 1)
]

print("LEGITIMATE DUCKDNS RECORDS")
print("==========================")
print("Total:", len(legitimate))

print(
    legitimate[
        ["URL", "Domain", "Title", "label"]
    ].to_string(index=False)
)