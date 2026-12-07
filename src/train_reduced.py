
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
    REDUCED_URL_FEATURES,
    select_reduced_url_features,
    get_evaluation_group,
)


def main():

    # 1. Load dataset
    print("\nLOADING DATASET...")

    X, y = load_dataset()
    labels = y["label"]

    # 2. Select reduced features
    X_reduced = select_reduced_url_features(X)

    print("Selected features:", len(REDUCED_URL_FEATURES))

    # 3. Create evaluation groups
    groups = X["Domain"].apply(get_evaluation_group)

    # 4. Reproduce the same train/test split
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X_reduced, labels, groups)
    )

    X_train = X_reduced.iloc[train_idx]
    X_test = X_reduced.iloc[test_idx]

    y_train = labels.iloc[train_idx]
    y_test = labels.iloc[test_idx]

    print("\nDATASET SPLIT")
    print("-------------")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    print("Training groups:", len(train_groups))
    print("Testing groups:", len(test_groups))
    print(
        "Group overlap:",
        len(train_groups.intersection(test_groups)),
    )

    # 5. Build model
    model = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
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

    # 6. Train
    print("\nTRAINING REDUCED RANDOM FOREST...")

    model.fit(X_train, y_train)

    print("Training completed.")

    # 7. Predict
    predictions = model.predict(X_test)

    phishing_index = list(model.classes_).index(0)

    phishing_scores = model.predict_proba(X_test)[
        :, phishing_index
    ]

    # 8. Evaluate
    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions,
    )

    phishing_auc = roc_auc_score(
        (y_test == 0).astype(int),
        phishing_scores,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    phishing_recall = matrix[0, 0] / matrix[0].sum()

    false_alarm_rate = matrix[1, 0] / matrix[1].sum()

    # 9. Display results
    print("\nREDUCED MODEL PERFORMANCE")
    print("==========================")

    print("Balanced accuracy:", round(balanced_accuracy, 4))
    print("Phishing ROC-AUC:", round(phishing_auc, 4))
    print("Phishing recall:", round(phishing_recall, 4))
    print(
        "Legitimate false alarm rate:",
        round(false_alarm_rate, 4),
    )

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

    print("\nCONFUSION MATRIX")
    print("----------------")
    print(matrix)

    # 10. Save Model B separately
    Path("models").mkdir(exist_ok=True)

    artifact = {
        "pipeline": model,
        "feature_columns": REDUCED_URL_FEATURES,
        "label_mapping": {
            0: "Phishing",
            1: "Legitimate",
        },
        "evaluation_grouping": (
            "registered_domain_with_shared_hosting_hostname"
        ),
    }

    joblib.dump(
        artifact,
        "models/reduced_url_rf.joblib",
    )

    print("\nMODEL SAVED: models/reduced_url_rf.joblib")


if __name__ == "__main__":
    main()
