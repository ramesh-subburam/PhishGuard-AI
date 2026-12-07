
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.data_loader import load_dataset
from src.preprocessing import select_reduced_url_features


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

    platform = "repl.co"

    is_platform = (
        domains.str.endswith("." + platform)
        | domains.eq(platform)
    )

    X_train = features.loc[~is_platform]
    X_test = features.loc[is_platform]

    y_train = labels.loc[~is_platform]
    y_test = labels.loc[is_platform]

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

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    # Find the probability column for legitimate class (1)
    legitimate_index = list(model.classes_).index(1)

    legitimate_scores = probabilities[:, legitimate_index]

    # Find phishing URLs incorrectly classified as legitimate
    error_mask = (
        (y_test == 0)
        & (predictions == 1)
    )

    errors = X.loc[X_test.index[error_mask]].copy()

    errors["actual_label"] = y_test.loc[error_mask]
    errors["predicted_label"] = predictions[error_mask]
    errors["legitimate_probability"] = legitimate_scores[error_mask]

    print("\nMISCLASSIFIED URLS")
    print("==================")

    if errors.empty:
        print("No misclassified URLs found.")
    else:
        print(errors[
            [
                "URL",
                "Domain",
                "actual_label",
                "predicted_label",
                "legitimate_probability",
            ]
        ].to_string(index=False))

        print("\nFEATURE VALUES")
        print("==============")

        print(
            X.loc[errors.index, features.columns]
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
