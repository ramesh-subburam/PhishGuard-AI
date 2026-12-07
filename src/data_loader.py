
import pandas as pd
from ucimlrepo import fetch_ucirepo


def load_dataset():
    """Download and load the PhiUSIIL phishing dataset."""

    dataset = fetch_ucirepo(id=967)

    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    # Remove duplicate URLs, keeping the first occurrence.
    keep = ~X["URL"].duplicated(keep="first")

    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].reset_index(drop=True)

    return X, y
