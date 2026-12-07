
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.pipeline import Pipeline

from src.data_loader import load_dataset
from src.preprocessing import (
    REDUCED_URL_FEATURES,
    select_reduced_url_features,
)


def main():

    print("\nLOADING DATASET...")

    X, y = load_dataset()
    labels = y["label"]

    # Select the same 15 features used by Model B
    features = select_reduced_url_features(X)

    # Identify web.app records
    domain = X["Domain"].astype(str).str.lower().str.strip()

    is_web_app = (
        domain.str.endswith(".web.app")
        | domain.eq("web.app")
    )

    # Separate training and unseen test data
    X_train = features.loc[~is_web_app]
    X_test = features.loc[is_web_app]

    y_train = labels.loc[~is_web_app]
    y_test = labels.loc[is_web_app]

    print("\nUNSEEN PLATFORM TEST")
    print("====================")
    print("Platform: web.app")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training phishing:", (y_train == 0).sum())
    print("Training legitimate:", (y_train == 1).sum())
    print("Test phishing:", (y_test == 0).sum())
    print("Test legitimate:", (y_test == 1).sum())

    # Build Model B with the same settings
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

    print("Training completed.")

    # Predictions
    predictions = model.predict(X_test)

    # Evaluation
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    phishing_caught = matrix[0, 0]
    phishing_missed = matrix[0, 1]

    phishing_recall = (
        phishing_caught / (phishing_caught + phishing_missed)
    )

    print("\nUNSEEN PLATFORM RESULTS")
    print("=======================")

    print("Phishing caught:", phishing_caught)
    print("Phishing missed:", phishing_missed)
    print("Phishing recall:", round(phishing_recall, 4))

    print("\nPREDICTION DISTRIBUTION")
    print("-----------------------")
    print("Predicted phishing:", (predictions == 0).sum())
    print("Predicted legitimate:", (predictions == 1).sum())

    print("\nCONFUSION MATRIX")
    print("----------------")
    print(matrix)

    print("\nCLASSIFICATION REPORT")
    print("---------------------")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Phishing", "Legitimate"],
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
