"""Thermal-image analysis for UAV wildfire detection.

The detector treats grayscale intensity of a thermal frame as a temperature
proxy (0 -> T_MIN_C, 255 -> T_MAX_C).  It segments unusually hot regions,
scores the wildfire risk and estimates the head-fire spread rate.

This is a classical computer-vision pipeline (no training data required) and
is intended for a mini-project / prototype.  The calibration constants can be
replaced with values from the UAV sensor's radiometric metadata.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Thermal calibration: grayscale 0 -> T_MIN_C, grayscale 255 -> T_MAX_C.
T_MIN_C = 10.0
T_MAX_C = 120.0

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"}

RISK_LEVELS = ("Low", "Moderate", "High", "Extreme")


def is_allowed(filename: str) -> bool:
    """Return True when *filename* has an allowed image extension."""
    if "." not in filename:
        return False
    return filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------------------------------------------------------------------
# Image I/O helpers (unicode-safe on Windows)
# ---------------------------------------------------------------------------
def _read_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Unsupported or corrupt image file.")

    # Normalise non 8-bit sensor data (e.g. 16-bit radiometric TIFFs).
    if img.dtype == np.uint16:
        img = (img / 257.0).clip(0, 255).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    if img.ndim == 2:
        gray = img
        display = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        display = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
    else:
        display = img
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return display, gray


def _write_jpg(path: Path, image: np.ndarray, quality: int = 88) -> None:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not encode the processed image.")
    buffer.tofile(str(path))


def _to_temp(gray_value: float) -> float:
    return T_MIN_C + (float(gray_value) / 255.0) * (T_MAX_C - T_MIN_C)


# ---------------------------------------------------------------------------
# Detection pipeline
# ---------------------------------------------------------------------------
def _hotspot_mask(gray: np.ndarray, sensitivity: float) -> tuple[np.ndarray, float]:
    """Segment hot pixels using a blend of Otsu and percentile thresholds."""
    sensitivity = float(np.clip(sensitivity, 0, 100))

    # A flat frame (no thermal contrast) cannot contain a fire signature.
    if float(gray.std()) < 3.0:
        return np.zeros_like(gray), 255.0

    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Higher sensitivity -> lower percentile -> more pixels accepted.
    percentile = 99.5 - (sensitivity / 100.0) * 4.5  # 99.5 .. 95.0
    percentile_thr = float(np.percentile(gray, percentile))
    threshold = float(np.clip(max(otsu, percentile_thr), 150.0, 250.0))

    mask = np.where(gray >= threshold, 255, 0).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask, threshold


def _extract_hotspots(
    mask: np.ndarray, gray: np.ndarray, min_area: int
) -> list[dict[str, Any]]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    height, width = gray.shape
    total_px = float(height * width)
    hotspots: list[dict[str, Any]] = []

    for index in range(1, count):
        x, y, box_w, box_h, area = (int(v) for v in stats[index])
        if area < min_area:
            continue

        region = gray[y : y + box_h, x : x + box_w]
        component = labels[y : y + box_h, x : x + box_w] == index
        values = region[component]

        hotspots.append(
            {
                "x": x,
                "y": y,
                "w": box_w,
                "h": box_h,
                "area_px": area,
                "area_pct": round(area / total_px * 100.0, 2),
                "peak_gray": int(values.max()),
                "mean_gray": float(values.mean()),
            }
        )

    hotspots.sort(key=lambda item: item["area_px"], reverse=True)
    return hotspots


def _risk_score(
    fire_temp: float,
    area_pct: float,
    wind_speed: float,
    humidity: float,
    air_temp: float,
    slope: float,
    has_fire: bool,
) -> float:
    heat = float(np.clip((fire_temp - 40.0) / 70.0, 0.0, 1.0))
    area = float(np.clip(area_pct / 12.0, 0.0, 1.0))
    wind = float(np.clip(wind_speed / 45.0, 0.0, 1.0))
    dryness = float(np.clip((100.0 - humidity) / 100.0, 0.0, 1.0))
    ambient = float(np.clip((air_temp - 15.0) / 30.0, 0.0, 1.0))
    slope_factor = float(np.clip(slope / 40.0, 0.0, 1.0))

    if has_fire:
        score = 100.0 * (
            0.34 * heat
            + 0.25 * area
            + 0.15 * wind
            + 0.11 * dryness
            + 0.08 * ambient
            + 0.07 * slope_factor
        )
    else:
        # Weather-only background risk stays low: no heat signature = no fire.
        score = 100.0 * (
            0.30 * wind + 0.25 * dryness + 0.20 * ambient + 0.15 * slope_factor
        ) * 0.25

    return round(float(np.clip(score, 0.0, 100.0)), 1)


def _risk_level(score: float) -> str:
    if score < 25:
        return "Low"
    if score < 50:
        return "Moderate"
    if score < 75:
        return "High"
    return "Extreme"


def _priority(level: str) -> str:
    return {
        "Low": "No active fire signature — continue routine patrol.",
        "Moderate": "Increase UAV monitoring frequency and verify on next pass.",
        "High": "Dispatch suppression team; monitor the perimeter every 5 minutes.",
        "Extreme": "Immediate alert and aerial evacuation; deploy ground crews now.",
    }[level]


def _spread_rate(
    wind_speed: float, humidity: float, slope: float, fire_temp: float, has_fire: bool
) -> float:
    if not has_fire:
        return 0.0
    heat = float(np.clip((fire_temp - 40.0) / 70.0, 0.0, 1.0))
    humidity_factor = 0.55 + 0.45 * (1.0 - humidity / 100.0)
    rate = (
        0.22
        * (1.0 + 0.06 * wind_speed)
        * humidity_factor
        * (1.0 + max(slope, 0.0) / 120.0)
        * (0.6 + 0.9 * heat)
    )
    return round(float(np.clip(rate, 0.0, 15.0)), 2)


def _confidence(
    hotspots: list[dict[str, Any]], mask: np.ndarray, gray: np.ndarray, area_pct: float
) -> int:
    if not hotspots:
        return 0
    background = gray[mask == 0]
    background_mean = float(background.mean()) if background.size else 0.0
    peak = max(item["peak_gray"] for item in hotspots)
    contrast = max(peak - background_mean, 0.0)
    score = 42.0 + contrast * 1.6 + min(len(hotspots), 6) * 3.5 + min(area_pct, 10.0) * 0.8
    return int(np.clip(score, 25, 99))


def _render_overlay(
    display: np.ndarray,
    gray: np.ndarray,
    hotspots: list[dict[str, Any]],
    risk_level: str,
    max_temp: float,
) -> np.ndarray:
    overlay = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    overlay = cv2.addWeighted(overlay, 0.82, display, 0.18, 0)

    height, width = gray.shape
    thickness = max(2, int(round(min(width, height) / 320)))

    for hotspot in hotspots:
        x, y = hotspot["x"], hotspot["y"]
        box_w, box_h = hotspot["w"], hotspot["h"]
        cv2.rectangle(overlay, (x, y), (x + box_w, y + box_h), (90, 255, 120), thickness)
        label = f"#{hotspot['id']} {hotspot['max_temp']:.0f}C"
        label_y = y - 7 if y - 7 > 16 else y + 16
        cv2.putText(
            overlay,
            label,
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            label,
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (120, 255, 160),
            1,
            cv2.LINE_AA,
        )

    if hotspots:
        text = f"HOTSPOTS {len(hotspots)}   PEAK {max_temp:.0f} C   RISK {risk_level.upper()}"
    else:
        text = f"NO ACTIVE FIRE SIGNATURE   RISK {risk_level.upper()}"

    scale = max(0.5, min(0.85, width / 1300.0))
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pad = max(10, int(8 * scale + 6))
    box = (8, 8, 8 + text_w + pad * 2, 8 + text_h + pad * 2)

    banner = overlay.copy()
    cv2.rectangle(banner, (box[0], box[1]), (box[2], box[3]), (8, 10, 16), -1)
    cv2.addWeighted(banner, 0.62, overlay, 0.38, 0, overlay)
    cv2.putText(
        overlay,
        text,
        (box[0] + pad, box[3] - pad),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (235, 242, 255),
        1,
        cv2.LINE_AA,
    )
    return overlay


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def analyze_image(
    source: str | Path,
    upload_dir: str | Path,
    result_dir: str | Path,
    *,
    sensitivity: float = 70.0,
    wind_speed: float = 15.0,
    humidity: float = 40.0,
    air_temp: float = 32.0,
    slope: float = 5.0,
) -> dict[str, Any]:
    """Analyse a thermal frame and save display + annotated copies.

    Returns a dictionary ready to be persisted and rendered.
    """
    source = Path(source)
    upload_dir = Path(upload_dir)
    result_dir = Path(result_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    display, gray = _read_image(source)
    height, width = gray.shape

    mask, threshold = _hotspot_mask(gray, sensitivity)
    min_area = max(12, int(height * width * 0.00015))
    raw_hotspots = _extract_hotspots(mask, gray, min_area)

    hotspots: list[dict[str, Any]] = []
    for index, item in enumerate(raw_hotspots[:8], start=1):
        hotspots.append(
            {
                "id": index,
                "x": item["x"],
                "y": item["y"],
                "w": item["w"],
                "h": item["h"],
                "area_px": item["area_px"],
                "area_pct": item["area_pct"],
                "max_temp": round(_to_temp(item["peak_gray"]), 1),
                "mean_temp": round(_to_temp(item["mean_gray"]), 1),
            }
        )

    hotspot_px = int(np.count_nonzero(mask))
    area_pct = round(hotspot_px / float(height * width) * 100.0, 2)
    has_fire = bool(hotspots)

    scene_peak_gray = int(gray.max())
    fire_temp = (
        round(_to_temp(max(item["peak_gray"] for item in raw_hotspots)), 1)
        if has_fire
        else 0.0
    )

    score = _risk_score(
        fire_temp, area_pct, wind_speed, humidity, air_temp, slope, has_fire
    )
    level = _risk_level(score)
    spread = _spread_rate(wind_speed, humidity, slope, fire_temp, has_fire)
    eta = int(round(60.0 / spread)) if spread > 0.02 else None
    confidence = _confidence(raw_hotspots, mask, gray, area_pct)

    uid = uuid.uuid4().hex[:12]
    original_file = f"thermal_{uid}.jpg"
    result_file = f"result_{uid}.jpg"

    _write_jpg(upload_dir / original_file, display)
    _write_jpg(
        result_dir / result_file,
        _render_overlay(display, gray, hotspots, level, _to_temp(scene_peak_gray)),
        quality=90,
    )

    return {
        "original_file": original_file,
        "result_file": result_file,
        "width": width,
        "height": height,
        "hotspot_count": len(hotspots),
        "hotspot_area_pct": area_pct,
        "max_temp": round(_to_temp(scene_peak_gray), 1),
        "fire_temp": fire_temp,
        "mean_temp": round(_to_temp(float(gray.mean())), 1),
        "risk_score": score,
        "risk_level": level,
        "priority": _priority(level),
        "confidence": confidence,
        "spread_kmh": spread,
        "eta_1km": eta,
        "threshold_gray": int(round(threshold)),
        "hotspots": hotspots,
    }
