
import sys
import json
import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download
from pathlib import Path
from datetime import datetime
from urllib.parse import urlsplit


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "raw_url_rf_source_weighted_experiment.joblib"
)

from src.url_feature_extractor import extract_url_features

from src.explainability import (
    explain_phishing_prediction
)

from src.threat_intelligence import (
    check_url_against_phishtank
)

from src.history_store import (
    initialize_database,
    save_analysis,
    get_recent_analyses,
    get_history_count,
    clear_history
)


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.main-title {
    font-size: 38px;
    font-weight: 750;
    letter-spacing: -1px;
}

.subtitle {
    color: #A0AAB8;
    font-size: 16px;
    margin-bottom: 20px;
}

.section-title {
    font-size: 21px;
    font-weight: 650;
    margin-top: 20px;
}

div.stButton > button {
    border-radius: 8px;
    min-height: 42px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. SESSION STATE
# ==========================================

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# ==========================================
# 5. INITIALIZE SQLITE
# ==========================================

try:

    initialize_database()

except Exception as error:

    st.error(
        f"Database initialization failed: {error}"
    )

    st.stop()



# ==========================================
# 6. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    if MODEL_PATH.exists():
        model_file = MODEL_PATH

    else:
        model_file = hf_hub_download(
            repo_id="ram1170/phishguard-ai-model",
            filename="raw_url_rf_source_weighted_experiment.joblib"
        )

    artifact = joblib.load(model_file)

    pipeline = artifact.get("pipeline")

    feature_columns = artifact.get("feature_columns")

    if pipeline is None or feature_columns is None:

        raise ValueError(
            "Model artifact is missing required components."
        )

    if not hasattr(pipeline, "predict_proba"):

        raise ValueError(
            "Model does not support probability predictions."
        )

    return pipeline, feature_columns, artifact


# ==========================================
# 7. URL VALIDATION
# ==========================================

def validate_url(url):

    url = url.strip()

    if not url:
        return False, "Please enter a URL."

    if len(url) > 10000:
        return False, "URL is too long."

    if any(char.isspace() for char in url):
        return False, "URL must not contain unencoded spaces."

    try:

        parsed = urlsplit(url)

        if parsed.scheme.lower() not in ("http", "https"):
            return False, "Use an http:// or https:// URL."

        if not parsed.hostname:
            return False, "Could not identify a hostname."

        if parsed.username or parsed.password:

            return False, (
                "URLs containing embedded credentials "
                "are not accepted."
            )

        _ = parsed.port

        return True, ""

    except ValueError:

        return False, "Invalid URL format."


# ==========================================
# 8. FEATURE DESCRIPTIONS
# ==========================================

FEATURE_DESCRIPTIONS = {

    "URLLength": "Total number of characters in the URL.",

    "DomainLength": "Number of characters in the hostname.",

    "IsDomainIP": "Whether the hostname is an IP address.",

    "TLDLength": "Length of the top-level domain suffix.",

    "NoOfSubDomain": "Number of extracted subdomain labels.",

    "NoOfLettersInURL": "Total alphabetic characters in the URL.",

    "LetterRatioInURL": "Proportion of URL characters that are letters.",

    "NoOfDegitsInURL": "Total numeric characters in the URL.",

    "DegitRatioInURL": "Proportion of URL characters that are digits.",

    "NoOfEqualsInURL": "Number of equals signs.",

    "NoOfQMarkInURL": "Number of question marks.",

    "NoOfAmpersandInURL": "Number of ampersands.",

    "NoOfOtherSpecialCharsInURL": "Other punctuation characters.",

    "SpacialCharRatioInURL": "Proportion of other punctuation.",

    "IsHTTPS": "Whether the URL uses HTTPS."

}


# ==========================================
# 9. URL CHARACTERISTIC ANALYSIS
# ==========================================

def inspect_url(url, features):

    parsed = urlsplit(url)

    observations = []

    if features["IsHTTPS"] == 1:

        observations.append({

            "Characteristic": "HTTPS connection",

            "Observation": "The URL uses HTTPS.",

            "Explanation": (
                "HTTPS does not prove that a website is legitimate."
            )

        })

    else:

        observations.append({

            "Characteristic": "HTTP connection",

            "Observation": "The URL does not use HTTPS.",

            "Explanation": (
                "The connection may lack transport encryption."
            )

        })

    if features["IsDomainIP"] == 1:

        observations.append({

            "Characteristic": "IP address hostname",

            "Observation": "The hostname is an IP address.",

            "Explanation": (
                "This can occur on legitimate and malicious services."
            )

        })

    if features["URLLength"] >= 75:

        observations.append({

            "Characteristic": "Long URL",

            "Observation": (
                f"{features['URLLength']} characters."
            ),

            "Explanation": (
                "URL length alone is not proof of phishing."
            )

        })

    if features["NoOfSubDomain"] >= 3:

        observations.append({

            "Characteristic": "Multiple subdomains",

            "Observation": (
                f"{features['NoOfSubDomain']} subdomain labels."
            ),

            "Explanation": (
                "Check which organization controls the registered domain."
            )

        })

    if features["DegitRatioInURL"] >= 0.20:

        observations.append({

            "Characteristic": "High digit ratio",

            "Observation": (
                f"{features['DegitRatioInURL']:.1%} digits."
            ),

            "Explanation": (
                "Numbers occur in both legitimate and malicious URLs."
            )

        })

    if features["SpacialCharRatioInURL"] >= 0.20:

        observations.append({

            "Characteristic": "High punctuation ratio",

            "Observation": (
                f"{features['SpacialCharRatioInURL']:.1%} punctuation."
            ),

            "Explanation": (
                "Punctuation patterns are not conclusive evidence of phishing."
            )

        })

    if parsed.query:

        observations.append({

            "Characteristic": "Query parameters",

            "Observation": "The URL contains query parameters.",

            "Explanation": (
                "Inspect their purpose before entering sensitive information."
            )

        })

    if not observations:

        observations.append({

            "Characteristic": "No selected review indicators",

            "Observation": (
                "No configured structural checks were triggered."
            ),

            "Explanation": (
                "This does not establish that the website is safe."
            )

        })

    return pd.DataFrame(observations)


# ==========================================
# 10. THREAT INTELLIGENCE DISPLAY
# ==========================================

def display_threat_intelligence(threat):

    st.markdown("### 🛡️ Threat Intelligence")

    if not threat["available"]:

        st.warning(
            "Threat-intelligence data is unavailable. "
            "No conclusion can be made."
        )

        if threat.get("error"):
            st.caption(threat["error"])

        return

    if threat["match"] is True:

        st.error(
            "🚨 Exact URL match found in the stored "
            "PhishTank verified-online snapshot."
        )

        st.write(
            "**Match type:**",
            threat["match_type"]
        )

        st.write(
            "**Matched URL:**",
            threat["matched_url"]
        )

        st.warning(
            "This is a match in the stored snapshot. "
            "It does not establish the URL's current live status."
        )

    elif threat["match"] is False:

        st.info(
            "No exact URL match found in the stored "
            "PhishTank snapshot."
        )

        st.caption(
            "No match does not mean the website is safe."
        )

    else:

        st.warning(
            "The URL could not be checked."
        )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Indexed URLs",
            f"{threat['record_count']:,}"
        )

    with col2:

        st.write("Snapshot prepared")

        st.caption(
            threat["snapshot_timestamp"]
        )

    st.caption(
        "Offline PhishTank lookup. No live API request was made."
    )


# ==========================================
# 11. SAVE RECORD TO SQLITE
# ==========================================

def persist_analysis(result, model_name):

    threat = result["threat_intelligence"]

    explanation = result["explanation"]

    if explanation is not None:

        explanation_records = (
            explanation["explanations"]
            .to_dict(orient="records")
        )

    else:

        explanation_records = []

    database_record = {

        "created_at": result["timestamp"],

        "url": result["url"],

        "prediction": result["prediction"],

        "phishing_score": result["phishing_score"],

        "threat_status": threat.get("status"),

        "threat_match": threat.get("match"),

        "threat_source": threat.get("source"),

        "threat_match_type": threat.get("match_type"),

        "threat_matched_url": threat.get("matched_url"),

        "threat_snapshot_timestamp": (
            threat.get("snapshot_timestamp")
        ),

        "features": result["features"],

        "shap_explanation": explanation_records,

        "model_name": model_name

    }

    return save_analysis(database_record)


# ==========================================
# 12. APPLICATION HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🛡️ PhishGuard AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered phishing URL analysis and threat intelligence'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 13. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🛡️ PhishGuard AI")

    st.caption("URL Security Analyzer")

    st.divider()

    st.subheader("About")

    st.write(
        "Analyze URL structures using machine learning "
        "and compare exact URLs against a local threat-intelligence snapshot."
    )

    st.divider()

    st.subheader("Detection Systems")

    st.write("• Random Forest classification")

    st.write("• SHAP model explanations")

    st.write("• PhishTank exact URL matching")

    st.write("• SQLite persistent history")

    st.divider()

    try:

        total_records = get_history_count()

        st.metric(
            "Saved analyses",
            total_records
        )

    except Exception as error:

        st.error(
            f"Could not read history count: {error}"
        )

    st.divider()

    st.caption("Version 1.4 — Experimental Prototype")


# ==========================================
# 14. LOAD MODEL
# ==========================================

try:

    model, feature_columns, model_artifact = load_model()

    st.success(
        f"Source-weighted model loaded · "
        f"{len(feature_columns)} features"
    )

    model_name = MODEL_PATH.name

except Exception as error:

    st.error(
        f"Model loading failed: {error}"
    )

    st.stop()


# ==========================================
# 15. EXPERIMENTAL WARNING
# ==========================================

st.warning(
    "**Experimental model:** Independent testing still shows "
    "false-positive and generalization problems. Predictions "
    "are not verified security verdicts."
)


# ==========================================
# 16. URL INPUT
# ==========================================

st.markdown(
    '<div class="section-title">Analyze a URL</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter a complete website URL for analysis."
)

with st.form("url_analysis_form"):

    url_input = st.text_input(
        "Website URL",
        placeholder="https://example.com/",
        help="Only URL text is analyzed. The website is not opened."
    )

    analyze_button = st.form_submit_button(
        "🔍 Analyze URL",
        type="primary",
        use_container_width=True
    )


# ==========================================
# 17. RUN ANALYSIS
# ==========================================

if analyze_button:

    is_valid, error_message = validate_url(url_input)

    if not is_valid:

        st.error(error_message)

    else:

        try:

            with st.spinner(
                "Analyzing URL and saving results..."
            ):

                cleaned_url = url_input.strip()

                # ------------------------------
                # FEATURE EXTRACTION
                # ------------------------------

                features = extract_url_features(
                    cleaned_url
                )

                feature_data = pd.DataFrame(
                    [features]
                )

                feature_data = feature_data[
                    feature_columns
                ]

                # ------------------------------
                # MACHINE LEARNING
                # ------------------------------

                prediction = int(
                    model.predict(feature_data)[0]
                )

                probabilities = model.predict_proba(
                    feature_data
                )[0]

                classes = list(model.classes_)

                phishing_column = classes.index(0)

                phishing_score = float(
                    probabilities[phishing_column]
                )

                # ------------------------------
                # SHAP
                # ------------------------------

                explanation_result = None

                explanation_error = None

                try:

                    explanation_result = (
                        explain_phishing_prediction(
                            model,
                            feature_data,
                            feature_columns,
                            top_n=10
                        )
                    )

                except Exception as shap_error:

                    explanation_error = str(shap_error)

                # ------------------------------
                # THREAT INTELLIGENCE
                # ------------------------------

                try:

                    threat_result = (
                        check_url_against_phishtank(
                            cleaned_url
                        )
                    )

                except Exception as threat_error:

                    threat_result = {

                        "available": False,

                        "match": None,

                        "status": "unavailable",

                        "source": "PhishTank",

                        "match_type": None,

                        "matched_url": None,

                        "record_count": 0,

                        "snapshot_timestamp": "Unknown",

                        "message": "Threat lookup failed.",

                        "error": str(threat_error)

                    }

            # ------------------------------
            # BUILD RESULT
            # ------------------------------

            result = {

                "url": cleaned_url,

                "prediction": prediction,

                "phishing_score": phishing_score,

                "timestamp": datetime.now().astimezone().isoformat(
                    timespec="seconds"
                ),

                "features": features,

                "explanation": explanation_result,

                "explanation_error": explanation_error,

                "threat_intelligence": threat_result

            }

            # ------------------------------
            # SAVE TO SQLITE
            # ------------------------------

            try:

                record_id = persist_analysis(
                    result,
                    model_name
                )

                result["database_id"] = record_id

                result["saved"] = True

            except Exception as database_error:

                result["saved"] = False

                result["database_error"] = str(
                    database_error
                )

            st.session_state.latest_result = result

        except Exception as error:

            st.error(
                f"Analysis failed: {error}"
            )


# ==========================================
# 18. DISPLAY LATEST RESULT
# ==========================================

result = st.session_state.latest_result

if result:

    st.divider()

    st.markdown("### Analysis Result")

    col1, col2 = st.columns(2)

    with col1:

        if result["prediction"] == 0:

            st.error(
                "🚨 Flagged for security review"
            )

        else:

            st.info(
                "Not flagged by this model"
            )

    with col2:

        st.metric(
            "Raw phishing model score",
            f"{result['phishing_score']:.2%}"
        )

    st.progress(
        result["phishing_score"],
        text="Experimental model score"
    )

    st.caption(
        "Uncalibrated model score, not a verified probability of malicious activity."
    )

    st.code(
        result["url"],
        language=None
    )

    if result["saved"]:

        st.success(
            f"Analysis permanently saved to local history "
            f"(Record ID: {result['database_id']})."
        )

    else:

        st.error(
            "Analysis completed, but database saving failed: "
            f"{result['database_error']}"
        )

    # ======================================
    # THREAT INTELLIGENCE
    # ======================================

    st.divider()

    display_threat_intelligence(
        result["threat_intelligence"]
    )

    # ======================================
    # SHAP
    # ======================================

    st.divider()

    st.markdown("### 🧠 Explainable AI — SHAP")

    if result["explanation"] is not None:

        shap_result = result["explanation"]

        if shap_result["probability_scale"]:

            col1, col2 = st.columns(2)

            col1.metric(
                "Base value",
                f"{shap_result['base_value']:.2%}"
            )

            col2.metric(
                "Reconstructed output",
                f"{shap_result['reconstructed_output']:.2%}"
            )

        else:

            st.warning(
                "SHAP contributions are not on the same scale "
                "as the displayed prediction probability."
            )

        explanations = shap_result["explanations"]

        chart_data = (
            explanations
            .set_index("Feature")["SHAP Contribution"]
            .sort_values()
        )

        st.markdown("#### Feature contribution chart")

        st.bar_chart(chart_data)

        st.markdown("#### Contribution details")

        st.dataframe(
            explanations[
                [
                    "Feature",
                    "URL Value",
                    "SHAP Contribution",
                    "Direction"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Positive values push the model towards phishing. "
            "Negative values push it away from phishing."
        )

    else:

        st.warning(
            "SHAP explanation unavailable."
        )

        st.caption(
            result["explanation_error"]
        )

    # ======================================
    # URL CHARACTERISTICS
    # ======================================

    st.divider()

    st.markdown("### URL Characteristics to Review")

    observations = inspect_url(
        result["url"],
        result["features"]
    )

    st.dataframe(
        observations,
        use_container_width=True,
        hide_index=True
    )

    # ======================================
    # FEATURE DETAILS
    # ======================================

    with st.expander("View all extracted features"):

        feature_rows = []

        for feature, value in result["features"].items():

            feature_rows.append({

                "Feature": feature,

                "Value": value,

                "Description": FEATURE_DESCRIPTIONS.get(
                    feature,
                    "Extracted URL characteristic."
                )

            })

        st.dataframe(
            pd.DataFrame(feature_rows),
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# 19. PERSISTENT ANALYSIS HISTORY
# ==========================================

st.divider()

st.markdown("### Recent Analysis History")

try:

    history_records = get_recent_analyses(
        limit=100
    )

    if history_records:

        history_rows = []

        for record in history_records:

            if record["prediction"] == 0:

                model_status = "Flagged for review"

            else:

                model_status = "Not flagged"

            if record["threat_status"] == "listed":

                threat_status = "Exact PhishTank match"

            elif record["threat_status"] == "not_found":

                threat_status = "No exact match"

            else:

                threat_status = "Unavailable"

            history_rows.append({

                "ID": record["id"],

                "Time": record["created_at"],

                "URL": record["url"],

                "Model prediction": model_status,

                "Phishing score": (
                    f"{record['phishing_score']:.2%}"
                ),

                "Threat intelligence": threat_status

            })

        history_df = pd.DataFrame(
            history_rows
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        # Download history
        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Saved History",
            data=csv_data,
            file_name="phishguard_saved_history.csv",
            mime="text/csv"
        )

        st.caption(
            "Showing the latest 100 saved analyses."
        )

    else:

        st.info(
            "No saved analyses yet. Analyze a URL to create your first record."
        )

    # --------------------------------------
    # HISTORY MANAGEMENT
    # --------------------------------------

    with st.expander("Manage saved history"):

        st.warning(
            "Deleting history permanently removes records "
            "from your local SQLite database."
        )

        confirm_delete = st.checkbox(
            "I understand that clearing history permanently deletes all saved records."
        )

        if st.button(
            "Delete All Saved History",
            disabled=not confirm_delete
        ):

            deleted_count = clear_history()

            st.session_state.latest_result = None

            st.success(
                f"Deleted {deleted_count} saved records."
            )

            st.rerun()

except Exception as error:

    st.error(
        f"Unable to load persistent history: {error}"
    )


# ==========================================
# 20. DATABASE INFORMATION
# ==========================================

with st.expander("Database information"):

    st.write(
        "Storage engine: SQLite"
    )

    st.write(
        "Database location:",
        "data/phishguard_history.db"
    )

    st.write(
        "Storage type: Local machine"
    )

    st.write(
        "Records are stored locally and are not "
        "automatically uploaded to an external service."
    )


# ==========================================
# 21. FOOTER
# ==========================================

st.divider()

st.caption(
    "PhishGuard AI | Research and Development Prototype"
)

st.caption(
    "Machine-learning predictions should not replace "
    "browser security warnings or professional security tools."
)
