
from pathlib import Path

import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.data_loader import load_dataset
from src.preprocessing import (
    URL_ONLY_FEATURES,
    select_url_features,
    get_evaluation_group,
)


def main():

    # --------------------------------------------------
    # 1. LOAD DATASET
    # --------------------------------------------------

    print("\nLOADING DATASET...")

    X, y = load_dataset()

    labels = y["label"]

    print("Dataset loaded successfully.")
    print("Total records:", len(X))

    # --------------------------------------------------
    # 2. SELECT URL FEATURES
    # --------------------------------------------------

    X_url = select_url_features(X)

    print("Selected features:", len(URL_ONLY_FEATURES))

    # --------------------------------------------------
    # 3. CREATE IMPROVED DOMAIN GROUPS
    # --------------------------------------------------

    groups = X["Domain"].apply(get_evaluation_group)

    # --------------------------------------------------
    # 4. SPLIT DATASET
    # --------------------------------------------------

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X_url, labels, groups)
    )

    X_train = X_url.iloc[train_idx]
    X_test = X_url.iloc[test_idx]

    y_train = labels.iloc[train_idx]
    y_test = labels.iloc[test_idx]

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    overlap = train_groups.intersection(test_groups)

    # --------------------------------------------------
    # 5. DISPLAY SPLIT INFORMATION
    # --------------------------------------------------

    print("\nDATASET SPLIT INFORMATION")
    print("-------------------------")

    print("TRAINING RECORDS:", len(X_train))
    print("TEST RECORDS:", len(X_test))

    print("TRAINING GROUPS:", len(train_groups))
    print("TEST GROUPS:", len(test_groups))

    print("GROUP OVERLAP:", len(overlap))

    print("\nTRAINING CLASS DISTRIBUTION:")
    print(y_train.value_counts(normalize=True).round(5))

    print("\nTEST CLASS DISTRIBUTION:")
    print(y_test.value_counts(normalize=True).round(5))

    # --------------------------------------------------
    # 6. CREATE RANDOM FOREST PIPELINE
    # --------------------------------------------------

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    # --------------------------------------------------
    # 7. TRAIN MODEL
    # --------------------------------------------------

    print("\nTRAINING RANDOM FOREST...")

    model.fit(X_train, y_train)

    print("Training completed.")

    # --------------------------------------------------
    # 8. MAKE PREDICTIONS
    # --------------------------------------------------

    predictions = model.predict(X_test)

    # Class 0 = Phishing
    # Class 1 = Legitimate

    phishing_index = list(model.classes_).index(0)

    phishing_scores = model.predict_proba(X_test)[
        :, phishing_index
    ]

    # --------------------------------------------------
    # 9. EVALUATE MODEL
    # --------------------------------------------------

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    phishing_auc = roc_auc_score(
        (y_test == 0).astype(int),
        phishing_scores
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    # Phishing recall
    phishing_recall = (
        matrix[0, 0] / matrix[0].sum()
    )

    # Legitimate false alarm rate
    false_alarm_rate = (
        matrix[1, 0] / matrix[1].sum()
    )

    # --------------------------------------------------
    # 10. DISPLAY RESULTS
    # --------------------------------------------------

    print("\nMODEL PERFORMANCE")
    print("=================")

    print(
        "Balanced accuracy:",
        round(balanced_accuracy, 4)
    )

    print(
        "Phishing ROC-AUC:",
        round(phishing_auc, 4)
    )

    print(
        "Phishing recall:",
        round(phishing_recall, 4)
    )

    print(
        "Legitimate false alarm rate:",
        round(false_alarm_rate, 4)
    )

    print("\nCLASSIFICATION REPORT")
    print("---------------------")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Phishing", "Legitimate"],
            zero_division=0
        )
    )

    print("\nCONFUSION MATRIX")
    print("----------------")

    print(
        "Rows = actual, columns = predicted"
    )

    print(
        "Order: phishing (0), legitimate (1)"
    )

    print(matrix)

    # --------------------------------------------------
    # 11. SAVE MODEL
    # --------------------------------------------------

    Path("models").mkdir(exist_ok=True)

    artifact = {
        "pipeline": model,
        "feature_columns": URL_ONLY_FEATURES,
        "label_mapping": {
            0: "Phishing",
            1: "Legitimate"
        },
        "evaluation_grouping": "registered_domain_with_shared_hosting_hostname"
    }

    joblib.dump(
        artifact,
        "models/url_only_rf.joblib"
    )

    print("\nMODEL SAVED:")
    print("models/url_only_rf.joblib")


if __name__ == "__main__":
    main()
