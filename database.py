"""SQLite persistence for SkyGuard detections, users and settings."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from werkzeug.security import generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
INSTANCE_DIR = BASE_DIR / "instance"
DB_PATH = INSTANCE_DIR / "wildfire.db"

LEVELS = ("Low", "Moderate", "High", "Extreme")

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT    NOT NULL,
    original_name    TEXT    NOT NULL,
    original_file    TEXT    NOT NULL,
    result_file      TEXT    NOT NULL,
    hotspot_count    INTEGER NOT NULL DEFAULT 0,
    hotspot_area_pct REAL    NOT NULL DEFAULT 0,
    max_temp         REAL    NOT NULL DEFAULT 0,
    fire_temp        REAL    NOT NULL DEFAULT 0,
    mean_temp        REAL    NOT NULL DEFAULT 0,
    risk_score       REAL    NOT NULL DEFAULT 0,
    risk_level       TEXT    NOT NULL DEFAULT 'Low',
    priority         TEXT    NOT NULL DEFAULT '',
    confidence       INTEGER NOT NULL DEFAULT 0,
    threshold_gray   INTEGER NOT NULL DEFAULT 0,
    wind_speed       REAL    NOT NULL DEFAULT 0,
    wind_dir         TEXT    NOT NULL DEFAULT 'N',
    humidity         REAL    NOT NULL DEFAULT 0,
    air_temp         REAL    NOT NULL DEFAULT 0,
    slope            REAL    NOT NULL DEFAULT 0,
    sensitivity      REAL    NOT NULL DEFAULT 70,
    spread_kmh       REAL    NOT NULL DEFAULT 0,
    eta_1km          INTEGER,
    hotspots         TEXT    NOT NULL DEFAULT '[]',
    latitude         REAL,
    longitude        REAL,
    altitude         REAL    NOT NULL DEFAULT 0,
    source           TEXT    NOT NULL DEFAULT 'upload',
    user_id          INTEGER,
    ml_probability   REAL,
    ml_enabled       INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_detections_created ON detections(created_at);

CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
"""

# Columns added after the first version of the project.  Keeping the migration
# here lets an existing wildfire.db survive an upgrade without losing scans.
MIGRATIONS: dict[str, str] = {
    "latitude": "REAL",
    "longitude": "REAL",
    "altitude": "REAL NOT NULL DEFAULT 0",
    "source": "TEXT NOT NULL DEFAULT 'upload'",
    "user_id": "INTEGER",
    "ml_probability": "REAL",
    "ml_enabled": "INTEGER NOT NULL DEFAULT 0",
}


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def init_db() -> None:
    with _connect() as connection:
        connection.executescript(SCHEMA)
        existing = {
            row["name"] for row in connection.execute("PRAGMA table_info(detections)")
        }
        for column, definition in MIGRATIONS.items():
            if column not in existing:
                connection.execute(
                    f"ALTER TABLE detections ADD COLUMN {column} {definition}"
                )
    seed_admin()


# ---------------------------------------------------------------------------
# Users / authentication
# ---------------------------------------------------------------------------
def seed_admin() -> None:
    """Create (or refresh) the admin account from environment variables."""
    username = (os.environ.get("ADMIN_USERNAME") or "admin").strip().lower()
    password = os.environ.get("ADMIN_PASSWORD") or "admin123"
    user = get_user(username)
    if user is None:
        create_user(username, password)
    elif os.environ.get("ADMIN_PASSWORD"):
        update_user_password(username, password)


def update_user_password(username: str, password: str) -> None:
    with _connect() as connection:
        connection.execute(
            "UPDATE users SET password_hash = ? WHERE username = ?",
            (generate_password_hash(password), username.strip().lower()),
        )


def create_user(username: str, password: str) -> int:
    with _connect() as connection:
        cursor = connection.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            (
                username.strip().lower(),
                generate_password_hash(password),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        return int(cursor.lastrowid)


def get_user(username: str) -> sqlite3.Row | None:
    with _connect() as connection:
        return connection.execute(
            "SELECT * FROM users WHERE username = ?", (username.strip().lower(),)
        ).fetchone()


def get_user_by_id(user_id: int) -> sqlite3.Row | None:
    with _connect() as connection:
        return connection.execute(
            "SELECT * FROM users WHERE id = ?", (int(user_id),)
        ).fetchone()


def user_exists(username: str) -> bool:
    return get_user(username) is not None


# ---------------------------------------------------------------------------
# Detections
# ---------------------------------------------------------------------------
def save_detection(data: dict[str, Any]) -> int:
    fields = [
        "created_at", "original_name", "original_file", "result_file",
        "hotspot_count", "hotspot_area_pct", "max_temp", "fire_temp",
        "mean_temp", "risk_score", "risk_level", "priority", "confidence",
        "threshold_gray", "wind_speed", "wind_dir", "humidity", "air_temp", "slope",
        "sensitivity", "spread_kmh", "eta_1km", "hotspots", "latitude",
        "longitude", "altitude", "source", "user_id", "ml_probability", "ml_enabled",
    ]
    values = [
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        data.get("original_name", "thermal_frame"),
        data.get("original_file", ""),
        data.get("result_file", ""),
        int(data.get("hotspot_count", 0)),
        float(data.get("hotspot_area_pct", 0)),
        float(data.get("max_temp", 0)),
        float(data.get("fire_temp", 0)),
        float(data.get("mean_temp", 0)),
        float(data.get("risk_score", 0)),
        data.get("risk_level", "Low"),
        data.get("priority", ""),
        int(data.get("confidence", 0)),
        int(data.get("threshold_gray", 0)),
        float(data.get("wind_speed", 0)),
        data.get("wind_dir", "N"),
        float(data.get("humidity", 0)),
        float(data.get("air_temp", 0)),
        float(data.get("slope", 0)),
        float(data.get("sensitivity", 70)),
        float(data.get("spread_kmh", 0)),
        data.get("eta_1km"),
        json.dumps(data.get("hotspots", [])),
        data.get("latitude"),
        data.get("longitude"),
        float(data.get("altitude", 0) or 0),
        data.get("source", "upload"),
        data.get("user_id"),
        data.get("ml_probability"),
        int(bool(data.get("ml_enabled", False))),
    ]

    placeholders = ", ".join("?" for _ in fields)
    with _connect() as connection:
        cursor = connection.execute(
            f"INSERT INTO detections ({', '.join(fields)}) VALUES ({placeholders})",
            values,
        )
        return int(cursor.lastrowid)


def get_detections(limit: int = 60) -> list[sqlite3.Row]:
    with _connect() as connection:
        return connection.execute(
            "SELECT * FROM detections ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()


def get_geo_detections(limit: int = 200) -> list[sqlite3.Row]:
    with _connect() as connection:
        return connection.execute(
            "SELECT id, created_at, risk_level, risk_score, latitude, longitude, "
            "original_name, source FROM detections "
            "WHERE latitude IS NOT NULL AND longitude IS NOT NULL "
            "ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()


def get_detection(detection_id: int) -> sqlite3.Row | None:
    with _connect() as connection:
        return connection.execute(
            "SELECT * FROM detections WHERE id = ?", (int(detection_id),)
        ).fetchone()


def delete_detection(detection_id: int) -> bool:
    with _connect() as connection:
        cursor = connection.execute(
            "DELETE FROM detections WHERE id = ?", (int(detection_id),)
        )
        return cursor.rowcount > 0


def get_stats() -> dict[str, Any]:
    with _connect() as connection:
        total = connection.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        high_risk = connection.execute(
            "SELECT COUNT(*) FROM detections WHERE risk_score >= 50"
        ).fetchone()[0]
        extreme = connection.execute(
            "SELECT COUNT(*) FROM detections WHERE risk_level = 'Extreme'"
        ).fetchone()[0]
        avg_risk = connection.execute(
            "SELECT COALESCE(AVG(risk_score), 0) FROM detections"
        ).fetchone()[0]
        avg_area = connection.execute(
            "SELECT COALESCE(AVG(hotspot_area_pct), 0) FROM detections"
        ).fetchone()[0]
        total_hotspots = connection.execute(
            "SELECT COALESCE(SUM(hotspot_count), 0) FROM detections"
        ).fetchone()[0]
        geo_count = connection.execute(
            "SELECT COUNT(*) FROM detections WHERE latitude IS NOT NULL "
            "AND longitude IS NOT NULL"
        ).fetchone()[0]
        rows = connection.execute(
            "SELECT risk_level, COUNT(*) AS amount FROM detections GROUP BY risk_level"
        ).fetchall()

    counts = {row["risk_level"]: row["amount"] for row in rows}
    distribution = [
        {
            "level": level,
            "count": counts.get(level, 0),
            "pct": round(counts.get(level, 0) / total * 100) if total else 0,
        }
        for level in LEVELS
    ]

    return {
        "total": total,
        "high_risk": high_risk,
        "extreme": extreme,
        "avg_risk": round(float(avg_risk), 1),
        "avg_area": round(float(avg_area), 2),
        "total_hotspots": int(total_hotspots),
        "geo_count": int(geo_count),
        "distribution": distribution,
    }
