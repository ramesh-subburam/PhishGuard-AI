
import numpy as np
import pandas as pd
import shap


def explain_phishing_prediction(
    pipeline,
    feature_dataframe,
    feature_columns,
    top_n=10
):
    """
    Explain one Random Forest prediction using SHAP.

    Positive SHAP contribution:
        Pushes the model output towards phishing.

    Negative SHAP contribution:
        Pushes the model output away from phishing.

    These explanations describe model behaviour.
    They do not establish whether a URL is malicious.
    """

    # ==========================================
    # 1. VALIDATE MODEL
    # ==========================================

    if not hasattr(pipeline, "named_steps"):
        raise ValueError(
            "Expected a scikit-learn Pipeline."
        )

    if "imputer" not in pipeline.named_steps:
        raise ValueError(
            "The pipeline does not contain an imputer."
        )

    if "classifier" not in pipeline.named_steps:
        raise ValueError(
            "The pipeline does not contain a classifier."
        )

    imputer = pipeline.named_steps["imputer"]

    classifier = pipeline.named_steps["classifier"]

    # ==========================================
    # 2. PREPARE FEATURES
    # ==========================================

    missing_features = [
        feature
        for feature in feature_columns
        if feature not in feature_dataframe.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    X = feature_dataframe[
        feature_columns
    ].copy()

    if len(X) != 1:
        raise ValueError(
            "This function currently explains one URL at a time."
        )

    transformed_features = imputer.transform(X)

    # ==========================================
    # 3. FIND PHISHING CLASS
    # ==========================================

    classes = list(classifier.classes_)

    if 0 not in classes:
        raise ValueError(
            "Phishing class 0 was not found."
        )

    phishing_index = classes.index(0)

    phishing_score = float(
        pipeline.predict_proba(X)[0][phishing_index]
    )

    # ==========================================
    # 4. CREATE SHAP EXPLAINER
    # ==========================================

    explainer = shap.TreeExplainer(
        classifier
    )

    shap_values = explainer.shap_values(
        transformed_features
    )

    # ==========================================
    # 5. HANDLE SHAP OUTPUT FORMATS
    # ==========================================

    if isinstance(shap_values, list):

        # Older SHAP versions:
        # One array per class.

        contributions = np.asarray(
            shap_values[phishing_index]
        )[0]

    else:

        shap_array = np.asarray(shap_values)

        if shap_array.ndim == 3:

            # Newer SHAP versions:
            # samples x features x classes

            contributions = shap_array[
                0,
                :,
                phishing_index
            ]

        elif shap_array.ndim == 2:

            # Single-output model explanation

            contributions = shap_array[0]

        else:

            raise ValueError(
                "Unexpected SHAP output shape: "
                f"{shap_array.shape}"
            )

    # ==========================================
    # 6. EXTRACT BASE VALUE
    # ==========================================

    expected_values = np.asarray(
        explainer.expected_value
    )

    expected_values = expected_values.reshape(-1)

    if len(expected_values) > phishing_index:

        base_value = float(
            expected_values[phishing_index]
        )

    else:

        base_value = float(
            expected_values[0]
        )

    reconstructed_output = float(
        base_value + contributions.sum()
    )

    # Check whether SHAP values reconstruct the
    # model's predicted phishing probability.
    probability_scale = np.isclose(
        reconstructed_output,
        phishing_score,
        atol=1e-3
    )

    # ==========================================
    # 7. BUILD EXPLANATION TABLE
    # ==========================================

    explanation = pd.DataFrame({

        "Feature": feature_columns,

        "URL Value": X.iloc[0].to_numpy(),

        "SHAP Contribution": contributions

    })

    explanation["Absolute Contribution"] = (
        explanation["SHAP Contribution"].abs()
    )

    explanation["Direction"] = np.where(
        explanation["SHAP Contribution"] > 0,
        "Towards phishing",
        np.where(
            explanation["SHAP Contribution"] < 0,
            "Away from phishing",
            "No contribution"
        )
    )

    explanation = explanation.sort_values(
        "Absolute Contribution",
        ascending=False
    ).head(top_n)

    explanation = explanation.reset_index(
        drop=True
    )

    # ==========================================
    # 8. RETURN EXPLANATION
    # ==========================================

    return {

        "phishing_score": phishing_score,

        "base_value": base_value,

        "reconstructed_output": reconstructed_output,

        "probability_scale": bool(probability_scale),

        "explanations": explanation

    }
