
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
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
    print("\nLOADING DATASET...")

    X, y = load_dataset()
    labels = y["label"]

    X_reduced = select_reduced_url_features(X)
    groups = X["Domain"].apply(get_evaluation_group)

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    results = []

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(X_reduced, labels, groups),
        start=1,
    ):
        print(f"\nTRAINING FOLD {fold}/5...")

        X_train = X_reduced.iloc[train_idx]
        X_test = X_reduced.iloc[test_idx]

        y_train = labels.iloc[train_idx]
        y_test = labels.iloc[test_idx]

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            )),
        ])

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        phishing_index = list(model.classes_).index(0)
        phishing_scores = model.predict_proba(X_test)[
            :, phishing_index
        ]

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        )

        balanced_accuracy = balanced_accuracy_score(
            y_test,
            predictions,
        )

        phishing_auc = roc_auc_score(
            (y_test == 0).astype(int),
            phishing_scores,
        )

        phishing_recall = matrix[0, 0] / matrix[0].sum()
        false_alarm_rate = matrix[1, 0] / matrix[1].sum()

        results.append({
            "balanced_accuracy": balanced_accuracy,
            "phishing_auc": phishing_auc,
            "phishing_recall": phishing_recall,
            "false_alarm_rate": false_alarm_rate,
        })

        print("Balanced accuracy:", round(balanced_accuracy, 4))
        print("Phishing ROC-AUC:", round(phishing_auc, 4))
        print("Phishing recall:", round(phishing_recall, 4))
        print("Legitimate false alarm rate:", round(false_alarm_rate, 4))

    print("\nFIVE-FOLD CROSS-VALIDATION SUMMARY")
    print("==================================")

    for metric in results[0]:
        values = [result[metric] for result in results]

        print(
            f"{metric}: "
            f"{np.mean(values):.4f} "
            f"+/- {np.std(values):.4f}"
        )


if __name__ == "__main__":
    main()
