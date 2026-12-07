
import pandas as pd

from pathlib import Path

from sklearn.metrics import confusion_matrix


BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_PATH = (
    BASE_DIR
    / "data"
    / "external"
    / "external_validation_results.csv"
)


def main():

    print("LOADING EXTERNAL PREDICTIONS...")

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"File not found: {RESULTS_PATH}"
        )

    df = pd.read_csv(RESULTS_PATH)

    required = [
        "label",
        "source",
        "phishing_probability"
    ]

    for column in required:
        if column not in df.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

    df = df.dropna(
        subset=required
    ).copy()

    y_true = df["label"].astype(int)

    scores = df["phishing_probability"].astype(float)

    # ==========================================
    # 1. PROBABILITY DISTRIBUTION
    # ==========================================

    print("\nPHISHING PROBABILITY DISTRIBUTION")
    print("=" * 70)

    quantiles = [
        0.00,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99,
        1.00
    ]

    print(
        df.groupby("source")["phishing_probability"]
        .quantile(quantiles)
        .unstack()
        .round(4)
        .to_string()
    )

    # ==========================================
    # 2. DEFAULT THRESHOLD PREDICTIONS
    # ==========================================

    print("\nPREDICTION DISTRIBUTION AT 0.50")
    print("=" * 70)

    predicted_at_default = (
        scores >= 0.50
    ).astype(int)

    for source in df["source"].unique():

        mask = (
            df["source"] == source
        )

        percentage = (
            predicted_at_default[mask].mean()
            * 100
        )

        print(
            f"{source}: "
            f"{percentage:.2f}% flagged as phishing"
        )

    # ==========================================
    # 3. THRESHOLD COMPARISON
    # ==========================================

    print("\nTHRESHOLD ANALYSIS")
    print("=" * 90)

    print(
        f"{'Threshold':<12}"
        f"{'Recall':>12}"
        f"{'Precision':>12}"
        f"{'False Alarm':>15}"
        f"{'Balanced Acc':>16}"
    )

    print("-" * 90)

    thresholds = [
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
        0.95,
        0.99
    ]

    for threshold in thresholds:

        # Label 0 = phishing
        predictions = (
            scores >= threshold
        ).map({
            True: 0,
            False: 1
        }).to_numpy()

        matrix = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        )

        tp = matrix[0, 0]
        fn = matrix[0, 1]
        fp = matrix[1, 0]
        tn = matrix[1, 1]

        recall = (
            tp / (tp + fn)
            if (tp + fn) else 0
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp) else 0
        )

        false_alarm = (
            fp / (fp + tn)
            if (fp + tn) else 0
        )

        specificity = 1 - false_alarm

        balanced_accuracy = (
            recall + specificity
        ) / 2

        print(
            f"{threshold:<12.2f}"
            f"{recall:>11.2%}"
            f"{precision:>11.2%}"
            f"{false_alarm:>14.2%}"
            f"{balanced_accuracy:>15.2%}"
        )

    # ==========================================
    # 4. COMPARE SOURCE SCORE MEDIANS
    # ==========================================

    print("\nSOURCE SCORE SUMMARY")
    print("=" * 70)

    summary = df.groupby("source")[
        "phishing_probability"
    ].agg([
        "mean",
        "median",
        "min",
        "max"
    ])

    print(summary.round(4).to_string())

    # ==========================================
    # 5. COMPLETE
    # ==========================================

    print("\nAUDIT COMPLETE")

    print(
        "\nIMPORTANT: This threshold analysis is "
        "diagnostic. Do not select a production "
        "threshold using this same validation set."
    )


if __name__ == "__main__":
    main()
