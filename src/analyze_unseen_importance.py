
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, recall_score
from src.data_loader import load_dataset
from src.preprocessing import (
    REDUCED_URL_FEATURES,
    select_reduced_url_features,
)


def main():

    print("\nLOADING DATASET...")

    X, y = load_dataset()
    features = select_reduced_url_features(X)
    labels = y["label"]

    domains = (
        X["Domain"]
        .astype(str)
        .str.lower()
        .str.strip()
        .str.rstrip(".")
    )

    is_repl = (
        domains.str.endswith(".repl.co")
        | domains.eq("repl.co")
    )

    X_train = features.loc[~is_repl]
    X_test = features.loc[is_repl]

    y_train = labels.loc[~is_repl]
    y_test = labels.loc[is_repl]

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    print("\nTRAINING MODEL...")
    model.fit(X_train, y_train)

    print("\nCALCULATING PERMUTATION IMPORTANCE...")

    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring=make_scorer(recall_score, pos_label=0),
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )

    importance = pd.DataFrame({
        "Feature": REDUCED_URL_FEATURES,
        "Importance": result.importances_mean,
        "Std": result.importances_std,
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False,
    )

    print("\nUNSEEN REPL.CO FEATURE IMPORTANCE")
    print("=================================")
    print(importance.to_string(index=False))


if __name__ == "__main__":
    main()
