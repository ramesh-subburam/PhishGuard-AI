
# PhishGuard AI

An experimental, explainable machine-learning project for analysing potentially phishing URLs.

PhishGuard AI combines URL-based machine-learning predictions, SHAP explanations, offline threat intelligence, and local scan-history storage in a Streamlit dashboard.

> **Research status:** This project is experimental. Its model has shown inconsistent performance across independent datasets. It is not a production-grade security product.

## Features

- URL analysis using 15 manually defined features.
- Random Forest machine-learning classification.
- SHAP-based prediction explanations.
- Offline PhishTank snapshot matching.
- SQLite scan history.
- CSV export.
- Interactive Streamlit dashboard.

## Technology Stack

Python 3.12, Streamlit, Scikit-learn, Pandas, NumPy, SHAP, Joblib, tldextract, SQLite and Pytest.

## Installation

Clone the repository:

```bash
git clone https://github.com/ramesh-subburam/PhishGuard-AI.git
cd PhishGuard-AI
```

Create a virtual environment:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Model Setup

The dashboard expects:

`models/raw_url_rf_source_weighted_experiment.joblib`

The trained model is excluded from GitHub. Copy your locally trained model artifact into the `models/` directory before launching the application.

The artifact must contain the trained pipeline and its corresponding feature-column definitions.

## Threat Intelligence Setup

The optional local PhishTank snapshot is expected at:

`data/external/external_phishing.csv`

Metadata is expected at:

`data/external/external_validation_metadata.json`

The integration uses an offline snapshot and exact normalized URL matching. It does not perform a live PhishTank lookup.

An unmatched URL must not be interpreted as safe.

## Launch the Dashboard

```bash
streamlit run app/streamlit_app.py
```

## Automated Testing

Install development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run tests:

```bash
python -m pytest -v
```

The automated tests cover URL feature extraction, domain grouping, SQLite history operations, and threat-intelligence normalization and matching.

GitHub Actions runs the tests automatically on pushes and pull requests.

## Research Dependencies

For dataset preparation and model experiments:

```bash
python -m pip install -r requirements-research.txt
```

## Dataset

The project uses the [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/).

The URL-only features use this project's own documented definitions. They do not claim to reproduce the original dataset's feature-generation formulas.

## Limitations

- Predictions can contain false positives and false negatives.
- Original-dataset performance does not establish real-world generalization.
- Model scores are uncalibrated.
- SHAP explanations describe model behaviour, not proof of malicious intent.
- PhishTank matching is limited to a local snapshot.

**Do not rely on PhishGuard AI as the sole protection against phishing or credential theft.**

## Project Status

Experimental machine-learning and cybersecurity research project.
