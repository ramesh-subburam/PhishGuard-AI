
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from src.data_loader import load_dataset
from src.url_feature_extractor import extract_url_features
from src.preprocessing import get_evaluation_group


def main():
    print("LOADING DATASET...")

    X, y = load_dataset()

    urls = X["URL"].astype(str)
    labels = y["label"].astype(int)

    print("Records:", len(urls))

    print("\nEXTRACTING FEATURES FROM RAW URLS...")

    feature_rows = []

    for index, url in enumerate(urls, start=1):
        feature_rows.append(extract_url_features(url))

        if index % 25000 == 0:
            print(f"Processed {index}/{len(urls)} URLs")

    features = pd.DataFrame(feature_rows)

    print("Feature matrix:", features.shape)
    print("Selected features:", len(features.columns))

    print("\nCREATING DOMAIN GROUPS...")

    groups = X["Domain"].apply(get_evaluation_group)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(features, labels, groups=groups)
    )

    X_train = features.iloc[train_idx]
    X_test = features.iloc[test_idx]

    y_train = labels.iloc[train_idx]
    y_test = labels.iloc[test_idx]

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    print("\nDATASET SPLIT")
    print("------------------------------")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training groups:", len(train_groups))
    print("Testing groups:", len(test_groups))
    print("Group overlap:", len(train_groups & test_groups))

    print("\nTRAINING RANDOM FOREST...")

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

    print("Training completed.")

    print("\nEVALUATING MODEL...")

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    # Labels: 0 = phishing, 1 = legitimate
    phishing_index = list(
        model.named_steps["classifier"].classes_
    ).index(0)

    phishing_probabilities = probabilities[:, phishing_index]

    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )

    phishing_auc = roc_auc_score(
        (y_test == 0).astype(int),
        phishing_probabilities,
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Phishing", "Legitimate"],
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    phishing_recall = (
        matrix[0, 0] / matrix[0].sum()
        if matrix[0].sum() else 0
    )

    legitimate_false_alarm_rate = (
        matrix[1, 0] / matrix[1].sum()
        if matrix[1].sum() else 0
    )

    print("\nRAW URL MODEL PERFORMANCE")
    print("=" * 60)
    print(f"Balanced accuracy: {balanced_accuracy:.4f}")
    print(f"Phishing ROC-AUC: {phishing_auc:.4f}")
    print(f"Phishing recall: {phishing_recall:.4f}")
    print(
        "Legitimate false alarm rate: "
        f"{legitimate_false_alarm_rate:.4f}"
    )

    print("\nCLASSIFICATION REPORT")
    print(report)

    print("CONFUSION MATRIX")
    print(matrix)

    print("\nSAVING MODEL...")

    artifact = {
        "pipeline": model,
        "feature_columns": list(features.columns),
        "label_mapping": {
            0: "Phishing",
            1: "Legitimate",
        },
        "feature_source": "raw_url",
        "evaluation_grouping": "get_evaluation_group",
    }

    joblib.dump(
        artifact,
        "models/raw_url_rf.joblib",
    )

    print("Saved: models/raw_url_rf.joblib")
    print("\nTRAINING COMPLETE")


if __name__ == "__main__":
    main()
