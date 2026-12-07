
import joblib
import pandas as pd

artifact = joblib.load("models/url_only_rf.joblib")

model = artifact["pipeline"]
features = artifact["feature_columns"]

forest = model.named_steps["classifier"]

importance = pd.DataFrame({
    "Feature": features,
    "Importance": forest.feature_importances_,
})

importance = importance.sort_values(
    by="Importance",
    ascending=False,
)

importance["Importance"] = importance["Importance"].round(5)

print("\nRANDOM FOREST FEATURE IMPORTANCE")
print("--------------------------------")
print(importance.to_string(index=False))

print("\nTOP 5 FEATURES:")
print(importance.head(5).to_string(index=False))

print(
    "\nTOP 5 COMBINED IMPORTANCE:",
    round(importance.head(5)["Importance"].sum(), 4),
)
