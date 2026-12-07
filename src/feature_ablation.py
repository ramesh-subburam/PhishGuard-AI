
import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from src.data_loader import load_dataset
from src.preprocessing import select_url_features
from src.train import RandomForestClassifier


# Load the dataset
X, y = load_dataset()
labels = y["label"]

# Select the URL features
X_url = select_url_features(X)

# Recreate the same domain-based split
groups = (
    X["Domain"]
    .astype(str)
    .str.lower()
    .str.replace(r"^www\.", "", regex=True)
)

from sklearn.model_selection import StratifiedGroupKFold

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

# Load the original trained model
artifact = joblib.load("models/url_only_rf.joblib")
original_model = artifact["pipeline"]

# Experiment A: all features
model_a = clone(original_model)
model_a.fit(X_train, y_train)

# Experiment B: remove HTTPS
X_train_b = X_train.drop(columns=["IsHTTPS"])
X_test_b = X_test.drop(columns=["IsHTTPS"])

model_b = clone(original_model)
model_b.fit(X_train_b, y_train)

# Evaluate both models
def evaluate_model(name, model, test_data):
    predictions = model.predict(test_data)

    phishing_index = list(model.classes_).index(0)
    phishing_scores = model.predict_proba(test_data)[:, phishing_index]

    auc = roc_auc_score(
        (y_test == 0).astype(int),
        phishing_scores
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    print(f"\n{name}")
    print("-" * 35)
    print("Balanced accuracy:", round(balanced_accuracy, 4))
    print("Phishing ROC-AUC:", round(auc, 4))


evaluate_model("MODEL A - ALL FEATURES", model_a, X_test)
evaluate_model("MODEL B - WITHOUT HTTPS", model_b, X_test_b)
