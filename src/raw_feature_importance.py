
import joblib
import pandas as pd


def main():
    print("LOADING RAW URL MODEL...")

    artifact = joblib.load("models/raw_url_rf.joblib")

    model = artifact["pipeline"]
    feature_names = artifact["feature_columns"]

    classifier = model.named_steps["classifier"]

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": classifier.feature_importances_,
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False,
    )

    print("\nRAW URL FEATURE IMPORTANCE")
    print("=" * 55)

    print(
        importance.to_string(
            index=False,
            formatters={
                "Importance": lambda x: f"{x:.5f}"
            },
        )
    )

    print("\nTOP 5 FEATURES")
    print(importance.head(5).to_string(index=False))

    print("\nANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
