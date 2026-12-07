
import json

import pytest

from src.history_store import (
    save_analysis,
    get_recent_analyses,
    get_history_count,
    delete_analysis,
    clear_history,
)


def make_record(url="https://example.com/"):
    return {
        "created_at": "2026-12-07 20:00:00",
        "url": url,
        "prediction": 1,
        "phishing_score": 0.0156,
        "threat_status": "not_found",
        "threat_match": False,
        "threat_source": "PhishTank",
        "threat_match_type": None,
        "threat_matched_url": None,
        "threat_snapshot_timestamp": "2026-12-07",
        "features": {
            "URLLength": 20,
            "IsHTTPS": 1,
        },
        "shap_explanation": [
            {
                "Feature": "URLLength",
                "SHAP Contribution": -0.05,
            }
        ],
        "model_name": "source_weighted_experiment",
    }


# ==========================================
# SAVE AND RETRIEVE TESTS
# ==========================================

def test_save_analysis_creates_record(tmp_path):
    db_path = tmp_path / "history.db"

    record_id = save_analysis(
        make_record(),
        db_path,
    )

    assert record_id == 1
    assert get_history_count(db_path) == 1


def test_retrieved_record_contains_correct_data(tmp_path):
    db_path = tmp_path / "history.db"

    save_analysis(make_record(), db_path)

    records = get_recent_analyses(
        db_path=db_path,
    )

    assert len(records) == 1
    assert records[0]["url"] == "https://example.com/"
    assert records[0]["prediction"] == 1
    assert records[0]["phishing_score"] == pytest.approx(0.0156)
    assert records[0]["model_name"] == "source_weighted_experiment"


def test_json_features_and_shap_are_stored_correctly(tmp_path):
    db_path = tmp_path / "history.db"

    save_analysis(make_record(), db_path)

    record = get_recent_analyses(db_path=db_path)[0]

    features = json.loads(record["features_json"])
    explanations = json.loads(record["shap_json"])

    assert features["URLLength"] == 20
    assert features["IsHTTPS"] == 1
    assert explanations[0]["Feature"] == "URLLength"


def test_history_is_returned_newest_first(tmp_path):
    db_path = tmp_path / "history.db"

    first_id = save_analysis(
        make_record("https://first.example/"),
        db_path,
    )

    second_id = save_analysis(
        make_record("https://second.example/"),
        db_path,
    )

    records = get_recent_analyses(db_path=db_path)

    assert second_id > first_id
    assert records[0]["url"] == "https://second.example/"
    assert records[1]["url"] == "https://first.example/"


def test_history_limit_is_respected(tmp_path):
    db_path = tmp_path / "history.db"

    for number in range(5):
        save_analysis(
            make_record(f"https://site{number}.example/"),
            db_path,
        )

    records = get_recent_analyses(
        limit=2,
        db_path=db_path,
    )

    assert len(records) == 2


# ==========================================
# DELETE AND CLEAR TESTS
# ==========================================

def test_delete_analysis_removes_one_record(tmp_path):
    db_path = tmp_path / "history.db"

    record_id = save_analysis(make_record(), db_path)

    deleted = delete_analysis(record_id, db_path)

    assert deleted == 1
    assert get_history_count(db_path) == 0


def test_delete_nonexistent_record_returns_zero(tmp_path):
    db_path = tmp_path / "history.db"

    save_analysis(make_record(), db_path)

    deleted = delete_analysis(999, db_path)

    assert deleted == 0
    assert get_history_count(db_path) == 1


def test_clear_history_removes_all_records(tmp_path):
    db_path = tmp_path / "history.db"

    for number in range(3):
        save_analysis(
            make_record(f"https://site{number}.example/"),
            db_path,
        )

    deleted = clear_history(db_path)

    assert deleted == 3
    assert get_history_count(db_path) == 0


def test_clear_empty_history_returns_zero(tmp_path):
    db_path = tmp_path / "history.db"

    save_analysis(make_record(), db_path)
    clear_history(db_path)

    assert clear_history(db_path) == 0


# ==========================================
# INPUT VALIDATION TESTS
# ==========================================

@pytest.mark.parametrize(
    "missing_field",
    [
        "created_at",
        "url",
        "prediction",
        "phishing_score",
    ],
)
def test_missing_required_field_raises_error(
    tmp_path,
    missing_field,
):
    db_path = tmp_path / "history.db"
    record = make_record()

    del record[missing_field]

    with pytest.raises(
        ValueError,
        match=f"Missing required field: {missing_field}",
    ):
        save_analysis(record, db_path)


def test_empty_url_is_rejected(tmp_path):
    db_path = tmp_path / "history.db"
    record = make_record(url="   ")

    with pytest.raises(ValueError, match="URL cannot be empty"):
        save_analysis(record, db_path)


@pytest.mark.parametrize("prediction", [-1, 2])
def test_invalid_prediction_is_rejected(tmp_path, prediction):
    db_path = tmp_path / "history.db"
    record = make_record()
    record["prediction"] = prediction

    with pytest.raises(ValueError, match="Prediction must be 0 or 1"):
        save_analysis(record, db_path)


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_invalid_phishing_score_is_rejected(tmp_path, score):
    db_path = tmp_path / "history.db"
    record = make_record()
    record["phishing_score"] = score

    with pytest.raises(
        ValueError,
        match="Phishing score must be between 0 and 1",
    ):
        save_analysis(record, db_path)


@pytest.mark.parametrize("score", [0.0, 1.0])
def test_boundary_phishing_scores_are_accepted(tmp_path, score):
    db_path = tmp_path / "history.db"
    record = make_record()
    record["phishing_score"] = score

    record_id = save_analysis(record, db_path)

    assert record_id == 1


@pytest.mark.parametrize("limit", [0, -1, 1.5, "10"])
def test_invalid_history_limit_is_rejected(tmp_path, limit):
    db_path = tmp_path / "history.db"

    with pytest.raises(ValueError, match="Limit must be a positive integer"):
        get_recent_analyses(limit=limit, db_path=db_path)
