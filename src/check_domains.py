
from src.data_loader import load_dataset

X, y = load_dataset()

print("FIRST 30 DOMAIN VALUES")
print("----------------------")

print(X["Domain"].head(30).to_string(index=False))

print("\nDOMAIN EXAMPLES WITH SUBDOMAINS")
print("--------------------------------")

subdomains = X[
    X["Domain"].astype(str).str.count(r"\.") >= 2
]

print(subdomains["Domain"].head(30).to_string(index=False))

print("\nDOMAIN STATISTICS")
print("-----------------")

print("Unique domains:", X["Domain"].nunique())

print(
    "Domains containing 2 or more dots:",
    len(subdomains)
)
