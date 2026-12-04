"""Optional machine-learning wildfire score for SkyGuard.

A tiny Logistic Regression model is trained on synthetic thermal samples. It
does not replace the CV detector — it provides a second "probability of fire"
signal that is blended into the final risk score when enabled.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from detector import RISK_LEVELS

MODEL_PATH = Path(__file__).resolve().parent / "instance" / "fire_model.joblib"
FEATURE_NAMES = (
    "max_temp",
    "hotspot_area_pct",
    "hotspot_count",
    "wind_speed",
    "humidity",
    "air_temp",
    "slope",
)


def _synthetic_training_set() -> tuple[np.ndarray, np.ndarray]:
    """Create a small deterministic dataset that mirrors the CV rules."""
    rng = np.random.default_rng(42)
    rows: list[list[float]] = []
    labels: list[int] = []

    # Non-fire scenes: cool with no hotspots.
    for _ in range(220):
        rows.append(
            [
                rng.uniform(10, 45),
                0.0,
                0.0,
                rng.uniform(0, 40),
                rng.uniform(10, 100),
                rng.uniform(5, 45),
                rng.uniform(0, 30),
            ]
        )
        labels.append(0)

    # Fire scenes: hot + at least one hotspot.
    for _ in range(220):
        area = rng.uniform(0.3, 18)
        count = int(rng.integers(1, 8))
        temp = rng.uniform(65, 120)
        rows.append(
            [
                temp,
                area,
                count,
                rng.uniform(0, 55),
                rng.uniform(5, 90),
                rng.uniform(15, 50),
                rng.uniform(0, 45),
            ]
        )
        labels.append(1)

    # Tricky warm-but-not-fire scenes.
    for _ in range(120):
        rows.append(
            [
                rng.uniform(46, 62),
                rng.uniform(0.0, 0.1),
                0.0,
                rng.uniform(5, 30),
                rng.uniform(30, 80),
                rng.uniform(20, 45),
                rng.uniform(0, 20),
            ]
        )
        labels.append(0)

    return np.array(rows, dtype=np.float32), np.array(labels, dtype=np.int32)


def _load_model():
    if MODEL_PATH.exists():
        try:
            import joblib

            return joblib.load(MODEL_PATH)
        except Exception:  # noqa: BLE001 - fall back to retraining
            pass
    return _train_and_save()


def _train_and_save():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    import joblib

    features, labels = _synthetic_training_set()
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    model.fit(features, labels)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


def predict_probability(detection: dict) -> float | None:
    """Return fire probability 0.0–1.0, or None if ML is unavailable."""
    try:
        model = _load_model()
    except Exception:  # noqa: BLE001
        return None

    vector = np.array(
        [[
            float(detection.get("max_temp", 0) or 0),
            float(detection.get("hotspot_area_pct", 0) or 0),
            float(detection.get("hotspot_count", 0) or 0),
            float(detection.get("wind_speed", 0) or 0),
            float(detection.get("humidity", 0) or 0),
            float(detection.get("air_temp", 0) or 0),
            float(detection.get("slope", 0) or 0),
        ]],
        dtype=np.float32,
    )
    probability = float(model.predict_proba(vector)[0][1])
    return round(max(0.0, min(probability, 1.0)), 4)


def blend_risk_score(base_score: float, probability: float | None) -> float:
    """Blend the classical score with the ML probability when present."""
    if probability is None:
        return float(base_score)
    blended = (0.6 * float(base_score)) + (0.4 * probability * 100.0)
    return round(max(0.0, min(blended, 100.0)), 1)


def risk_level(score: float) -> str:
    if score < 25:
        return "Low"
    if score < 50:
        return "Moderate"
    if score < 75:
        return "High"
    return "Extreme"
