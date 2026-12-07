
from src.data_loader import load_dataset
from src.preprocessing import (
    get_registered_domain,
    get_evaluation_group,
)

X, y = load_dataset()

old_groups = X["Domain"].apply(get_registered_domain)
new_groups = X["Domain"].apply(get_evaluation_group)

print("EVALUATION GROUP COMPARISON")
print("---------------------------")

print("Total records:", len(X))
print("Registered-domain groups:", old_groups.nunique())
print("New evaluation groups:", new_groups.nunique())

print(
    "\nGroups preserved for shared hosting:",
    new_groups.nunique() - old_groups.nunique()
)

# Check whether any evaluation group has conflicting labels
audit = X[["Domain"]].copy()
audit["label"] = y["label"].values
audit["group"] = new_groups

label_counts = audit.groupby("group")["label"].nunique()
conflicting_groups = label_counts[label_counts > 1]

print("\nGroups containing both labels:", len(conflicting_groups))

print("\nCLASS DISTRIBUTION")
print("------------------")
print(y["label"].value_counts())
