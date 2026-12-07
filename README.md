@'
# PhishGuard AI

**An experimental, explainable machine-learning project for analysing potentially phishing URLs.**

PhishGuard AI combines URL-based machine-learning predictions, feature explanations, offline threat-intelligence matching, and local scan-history storage in a Streamlit dashboard.

> **Research status:** This project is experimental. Its model has shown inconsistent performance across independent datasets. It is not a production-grade security product, and its predictions must not be treated as proof that a URL is malicious or safe.

## Features

- **URL analysis:** Extracts 15 manually defined URL characteristics.
- **Machine learning:** Uses a Random Forest classification pipeline.
- **Explainability:** Uses SHAP to examine feature contributions.
- **Threat intelligence:** Checks URLs against a locally stored PhishTank snapshot using conservative exact normalized URL matching.
- **Scan history:** Saves analysis records in a local SQLite database.
- **CSV export:** Allows users to export scan history from the dashboard.

## Technology Stack

- Python 3.12
- Streamlit
- Scikit-learn
- Pandas and NumPy
- SHAP
- Joblib
- tldextract
- SQLite
- Pytest

## Project Structure

```text
PhishGuard-AI/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── external/
│   └── .gitkeep
│
├── models/
│   └── .gitkeep
│
├── notebooks/
│
├── src/
│   ├── explainability.py
│   ├── history_store.py
│   ├── preprocessing.py
│   ├── threat_intelligence.py
│   └── url_feature_extractor.py
│
├── tests/
│   ├── test_history_store.py
│   ├── test_preprocessing.py
│   ├── test_threat_intelligence.py
│   └── test_url_feature_extractor.py
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── requirements.txt
├── requirements-dev.txt
├── requirements-research.txt
└── README.md