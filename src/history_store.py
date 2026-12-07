
import json
import sqlite3

from pathlib import Path


# ==========================================
# DATABASE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DB_PATH = (
    BASE_DIR
    / "data"
    / "phishguard_history.db"
)


# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_connection(db_path=DB_PATH):

    path = Path(db_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        str(path),
        timeout=10
    )

    connection.row_factory = sqlite3.Row

    return connection


# ==========================================
# INITIALIZE DATABASE
# ==========================================

def initialize_database(db_path=DB_PATH):

    connection = get_connection(db_path)

    try:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS analysis_history (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                created_at TEXT NOT NULL,

                url TEXT NOT NULL,

                prediction INTEGER NOT NULL,

                phishing_score REAL NOT NULL,

                threat_status TEXT,

                threat_match INTEGER,

                threat_source TEXT,

                threat_match_type TEXT,

                threat_matched_url TEXT,

                threat_snapshot_timestamp TEXT,

                features_json TEXT,

                shap_json TEXT,

                model_name TEXT

            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_analysis_created_at
            ON analysis_history(created_at)
        """)

        connection.commit()

    finally:

        connection.close()


# ==========================================
# SAVE ANALYSIS
# ==========================================

def save_analysis(record, db_path=DB_PATH):

    required_fields = [
        "created_at",
        "url",
        "prediction",
        "phishing_score"
    ]

    for field in required_fields:

        if field not in record:
            raise ValueError(
                f"Missing required field: {field}"
            )

    url = str(record["url"]).strip()

    if not url:
        raise ValueError("URL cannot be empty.")

    prediction = int(record["prediction"])

    if prediction not in (0, 1):
        raise ValueError(
            "Prediction must be 0 or 1."
        )

    phishing_score = float(
        record["phishing_score"]
    )

    if not 0 <= phishing_score <= 1:
        raise ValueError(
            "Phishing score must be between 0 and 1."
        )

    threat_match = record.get("threat_match")

    if threat_match is not None:

        threat_match = int(bool(threat_match))

    features_json = json.dumps(
        record.get("features", {}),
        default=str
    )

    shap_json = json.dumps(
        record.get("shap_explanation", []),
        default=str
    )

    initialize_database(db_path)

    connection = get_connection(db_path)

    try:

        cursor = connection.execute("""

            INSERT INTO analysis_history (

                created_at,
                url,
                prediction,
                phishing_score,
                threat_status,
                threat_match,
                threat_source,
                threat_match_type,
                threat_matched_url,
                threat_snapshot_timestamp,
                features_json,
                shap_json,
                model_name

            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

        """, (

            str(record["created_at"]),
            url,
            prediction,
            phishing_score,
            record.get("threat_status"),
            threat_match,
            record.get("threat_source"),
            record.get("threat_match_type"),
            record.get("threat_matched_url"),
            record.get("threat_snapshot_timestamp"),
            features_json,
            shap_json,
            record.get("model_name")

        ))

        connection.commit()

        return cursor.lastrowid

    finally:

        connection.close()


# ==========================================
# RETRIEVE RECENT HISTORY
# ==========================================

def get_recent_analyses(
    limit=100,
    db_path=DB_PATH
):

    if not isinstance(limit, int) or limit < 1:
        raise ValueError(
            "Limit must be a positive integer."
        )

    initialize_database(db_path)

    connection = get_connection(db_path)

    try:

        cursor = connection.execute("""

            SELECT *

            FROM analysis_history

            ORDER BY id DESC

            LIMIT ?

        """, (limit,))

        return [
            dict(row)
            for row in cursor.fetchall()
        ]

    finally:

        connection.close()


# ==========================================
# COUNT HISTORY RECORDS
# ==========================================

def get_history_count(db_path=DB_PATH):

    initialize_database(db_path)

    connection = get_connection(db_path)

    try:

        cursor = connection.execute("""
            SELECT COUNT(*)
            FROM analysis_history
        """)

        return cursor.fetchone()[0]

    finally:

        connection.close()


# ==========================================
# DELETE ONE RECORD
# ==========================================

def delete_analysis(record_id, db_path=DB_PATH):

    connection = get_connection(db_path)

    try:

        cursor = connection.execute("""

            DELETE FROM analysis_history
            WHERE id = ?

        """, (int(record_id),))

        connection.commit()

        return cursor.rowcount

    finally:

        connection.close()


# ==========================================
# CLEAR ALL HISTORY
# ==========================================

def clear_history(db_path=DB_PATH):

    connection = get_connection(db_path)

    try:

        cursor = connection.execute("""
            DELETE FROM analysis_history
        """)

        deleted_count = cursor.rowcount

        connection.commit()

        return deleted_count

    finally:

        connection.close()
