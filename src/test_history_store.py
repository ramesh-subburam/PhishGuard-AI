
import tempfile

from pathlib import Path

from src.history_store import (
    initialize_database,
    save_analysis,
    get_recent_analyses,
    get_history_count,
    clear_history
)


def main():

    print("TESTING PHISHGUARD SQLITE STORAGE...")

    with tempfile.TemporaryDirectory() as temp_dir:

        test_db = (
            Path(temp_dir)
            / "test_history.db"
        )

        # ==================================
        # 1. INITIALIZE
        # ==================================

        print("\nTEST 1: DATABASE INITIALIZATION")

        initialize_database(test_db)

        print("Database initialized successfully.")

        # ==================================
        # 2. SAVE RECORD
        # ==================================

        print("\nTEST 2: SAVE ANALYSIS")

        test_record = {

            "created_at": "2026-12-07 20:00:00",

            "url": "https://example.com/",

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
                "IsHTTPS": 1
            },

            "shap_explanation": [
                {
                    "Feature": "URLLength",
                    "SHAP Contribution": -0.05
                }
            ],

            "model_name": "source_weighted_experiment"

        }

        record_id = save_analysis(
            test_record,
            test_db
        )

        print("Saved record ID:", record_id)

        # ==================================
        # 3. COUNT RECORDS
        # ==================================

        print("\nTEST 3: COUNT RECORDS")

        count = get_history_count(test_db)

        print("Record count:", count)

        assert count == 1

        # ==================================
        # 4. RETRIEVE RECORD
        # ==================================

        print("\nTEST 4: RETRIEVE HISTORY")

        records = get_recent_analyses(
            limit=10,
            db_path=test_db
        )

        assert len(records) == 1

        assert records[0]["url"] == (
            "https://example.com/"
        )

        print("Retrieved URL:", records[0]["url"])

        print(
            "Retrieved phishing score:",
            records[0]["phishing_score"]
        )

        # ==================================
        # 5. VERIFY JSON DATA
        # ==================================

        print("\nTEST 5: VERIFY STORED FEATURES")

        import json

        saved_features = json.loads(
            records[0]["features_json"]
        )

        assert saved_features["URLLength"] == 20

        print("Feature JSON retrieved successfully.")

        # ==================================
        # 6. CLEAR HISTORY
        # ==================================

        print("\nTEST 6: CLEAR HISTORY")

        deleted = clear_history(test_db)

        print("Deleted records:", deleted)

        assert get_history_count(test_db) == 0

        print("Database is empty.")

        # ==================================
        # COMPLETE
        # ==================================

        print("\nALL SQLITE TESTS PASSED.")


if __name__ == "__main__":
    main()
