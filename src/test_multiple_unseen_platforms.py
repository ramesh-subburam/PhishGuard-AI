
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

from src.data_loader import load_dataset
from src.preprocessing import select_reduced_url_features


PLATFORMS = [
    "firebaseapp.com",
    "repl.co",
    "weeblysite.com",
]


def build_model():
    return Pipeline([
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

    print("\nMULTIPLE UNSEEN PLATFORM TEST")
    print("=============================")

    results = []

    for platform in PLATFORMS:

        print(f"\nTESTING: {platform}")
        print("-----------------------------")

        is_platform = (
            domains.str.endswith("." + platform)
            | domains.eq(platform)
        )

        X_train = features.loc[~is_platform]
        X_test = features.loc[is_platform]

        y_train = labels.loc[~is_platform]
        y_test = labels.loc[is_platform]

        if len(X_test) == 0:
            print("No records found. Skipping.")
            continue

        print("Training records:", len(X_train))
        print("Testing records:", len(X_test))
        print("Test phishing:", (y_test == 0).sum())
        print("Test legitimate:", (y_test == 1).sum())

        model = build_model()

        print("Training model...")
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        )

        phishing_total = matrix[0].sum()
        legitimate_total = matrix[1].sum()

        phishing_recall = (
            matrix[0, 0] / phishing_total
            if phishing_total else float("nan")
        )

        false_alarm_rate = (
            matrix[1, 0] / legitimate_total
            if legitimate_total else float("nan")
        )

        print("Phishing recall:", round(phishing_recall, 4))
        print(
            "Legitimate false alarm rate:",
            round(false_alarm_rate, 4)
            if legitimate_total else "Not measurable",
        )

        print("Confusion matrix:")
        print(matrix)

        results.append({
            "platform": platform,
            "records": len(X_test),
            "phishing_recall": phishing_recall,
            "false_alarm_rate": false_alarm_rate,
        })

    print("\nFINAL SUMMARY")
    print("=============")

    for result in results:
        print(result)


if __name__ == "__main__":
    main()
