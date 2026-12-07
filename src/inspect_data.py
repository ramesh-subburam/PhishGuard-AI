
from src.data_loader import load_dataset

X, y = load_dataset()

print("DATASET SHAPE:", X.shape)

print("\nFEATURE TYPES:")
print(X.dtypes.value_counts())

print("\nNUMERIC FEATURE SUMMARY:")
print(X.select_dtypes(include="number").describe().T.to_string())

print("\nTEXT FEATURE EXAMPLES:")
for column in X.select_dtypes(include="object").columns:
    print(f"\n{column}:")
    print(X[column].head(3).to_string(index=False))

print("\nTARGET DISTRIBUTION:")
print(y["label"].value_counts(normalize=True))
