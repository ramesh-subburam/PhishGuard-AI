
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.data_loader import load_dataset
from src.preprocessing import get_evaluation_group
from src.url_feature_extractor import extract_url_features


def evaluate_model(X_train, X_test, y_train, y_test):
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
    probabilities = model.predict_proba(X_test)

    classes = list(model.named_steps["classifier"].classes_)
    phishing_index = classes.index(0)

    phishing_probabilities = probabilities[:, phishing_index]

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    phishing_recall = (
        matrix[0, 0] / matrix[0].sum()
        if matrix[0].sum() else 0
    )

    false_alarm_rate = (
        matrix[1, 0] / matrix[1].sum()
        if matrix[1].sum() else 0
    )

    return {
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "phishing_auc": roc_auc_score(
            (y_test == 0).astype(int),
            phishing_probabilities,
        ),
        "phishing_recall": phishing_recall,
        "false_alarm_rate": false_alarm_rate,
        "confusion_matrix": matrix,
    }


def main():
    print("LOADING DATASET...")

    X, y = load_dataset()
    labels = y["label"].astype(int)

    print("\nEXTRACTING RAW URL FEATURES...")

    features = pd.DataFrame([
        extract_url_features(url)
        for url in X["URL"].astype(str)
    ])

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

    print("\nTRAINING MODEL A: ALL FEATURES...")

    result_a = evaluate_model(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    print("\nTRAINING MODEL B: WITHOUT HTTPS...")

    reduced_train = X_train.drop(columns=["IsHTTPS"])
    reduced_test = X_test.drop(columns=["IsHTTPS"])

    result_b = evaluate_model(
        reduced_train,
        reduced_test,
        y_train,
        y_test,
    )

    print("\nHTTPS ABLATION RESULTS")
    print("=" * 65)

    metrics = [
        ("Balanced accuracy", "balanced_accuracy"),
        ("Phishing ROC-AUC", "phishing_auc"),
        ("Phishing recall", "phishing_recall"),
        ("Legitimate false alarm rate", "false_alarm_rate"),
    ]

    print(f"{'Metric':35} {'All features':>14} {'Without HTTPS':>15}")

    for label, key in metrics:
        print(
            f"{label:35} "
            f"{result_a[key]:14.4f} "
            f"{result_b[key]:15.4f}"
        )

    print("\nMODEL A CONFUSION MATRIX")
    print(result_a["confusion_matrix"])

    print("\nMODEL B CONFUSION MATRIX")
    print(result_b["confusion_matrix"])

    print("\nEXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
