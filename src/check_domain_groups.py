
from src.data_loader import load_dataset
from src.preprocessing import get_registered_domain

X, y = load_dataset()

# Original grouping: remove only www.
original_groups = (
    X["Domain"]
    .astype(str)
    .str.lower()
    .str.replace(r"^www\.", "", regex=True)
)

# Improved grouping: use registered domains
registered_groups = X["Domain"].apply(get_registered_domain)

print("DOMAIN GROUPING COMPARISON")
print("--------------------------")

print("Total records:", len(X))

print("\nOriginal grouping")
print("Unique groups:", original_groups.nunique())

print("\nRegistered-domain grouping")
print("Unique groups:", registered_groups.nunique())

print("\nGroups merged by improved extraction:")
print(original_groups.nunique() - registered_groups.nunique())

# Find examples where multiple original domains
# now belong to the same registered domain.
comparison = X[["Domain"]].copy()
comparison["RegisteredDomain"] = registered_groups

merged = comparison.groupby("RegisteredDomain")["Domain"].nunique()
merged = merged[merged > 1].sort_values(ascending=False)

print("\nREGISTERED DOMAINS WITH MULTIPLE HOSTS")
print("--------------------------------------")
print(merged.head(15).to_string())
