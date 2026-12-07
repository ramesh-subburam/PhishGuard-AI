
import joblib
import pandas as pd

from pathlib import Path

from src.url_feature_extractor import extract_url_features
from src.explainability import explain_phishing_prediction


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "raw_url_rf.joblib"
)


def main():

    # ==========================================
    # 1. LOAD MODEL
    # ==========================================

    print("LOADING PHISHGUARD AI MODEL...")

    artifact = joblib.load(MODEL_PATH)

    model = artifact["pipeline"]

    feature_columns = artifact["feature_columns"]

    print("Model loaded.")
    print("Features:", len(feature_columns))

    # ==========================================
    # 2. GET URL
    # ==========================================

    print("\nENTER A URL TO EXPLAIN")

    url = input("URL: ").strip()

    if not url:
        print("No URL entered.")
        return

    # ==========================================
    # 3. EXTRACT FEATURES
    # ==========================================

    print("\nEXTRACTING FEATURES...")

    extracted_features = extract_url_features(url)

    feature_dataframe = pd.DataFrame(
        [extracted_features]
    )

    feature_dataframe = feature_dataframe[
        feature_columns
    ]

    # ==========================================
    # 4. RUN SHAP EXPLANATION
    # ==========================================

    print("\nGENERATING SHAP EXPLANATION...")

    result = explain_phishing_prediction(
        model,
        feature_dataframe,
        feature_columns,
        top_n=15
    )

    # ==========================================
    # 5. DISPLAY RESULT
    # ==========================================

    print("\nPREDICTION")
    print("=" * 60)

    prediction = int(
        model.predict(feature_dataframe)[0]
    )

    print(
        "Model prediction:",
        "Phishing" if prediction == 0
        else "Likely legitimate"
    )

    print(
        "Phishing model score:",
        f"{result['phishing_score']:.4%}"
    )

    # ==========================================
    # 6. DISPLAY SHAP INFORMATION
    # ==========================================

    print("\nSHAP EXPLANATION")
    print("=" * 60)

    print(
        "Base value:",
        round(result["base_value"], 6)
    )

    print(
        "Reconstructed output:",
        round(result["reconstructed_output"], 6)
    )

    print(
        "Matches phishing probability:",
        result["probability_scale"]
    )

    print("\nFEATURE CONTRIBUTIONS")
    print("=" * 85)

    print(
        result["explanations"].to_string(
            index=False
        )
    )

    print("\nINTERPRETATION")

    print(
        "Positive contribution = pushes model towards phishing."
    )

    print(
        "Negative contribution = pushes model away from phishing."
    )

    print(
        "These are model explanations, not proof of malicious activity."
    )

    if not result["probability_scale"]:

        print(
            "\nNOTE: Contributions are not on the same "
            "scale as the displayed phishing probability."
        )

    print("\nEXPLANATION COMPLETE")


if __name__ == "__main__":
    main()
