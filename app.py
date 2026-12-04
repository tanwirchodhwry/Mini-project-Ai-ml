"""SkyGuard — UAV thermal wildfire detection dashboard (Flask app)."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2
from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.utils import secure_filename

import alerts
import auth
import database
import ml_model
from detector import analyze_image, is_allowed

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
RESULT_DIR = BASE_DIR / "static" / "results"
SAMPLE_PATH = BASE_DIR / "static" / "samples" / "demo_thermal.jpg"

for directory in (UPLOAD_DIR, RESULT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY", "skyguard-dev-secret"),
    MAX_CONTENT_LENGTH=16 * 1024 * 1024,
)

database.init_db()

RISK_COLORS = {
    "Low": "#22c55e",
    "Moderate": "#f59e0b",
    "High": "#f97316",
    "Extreme": "#ef4444",
}

# ---------------------------------------------------------------------------
# Live feed state (single demo stream; good enough for a mini-project)
# ---------------------------------------------------------------------------
_live_lock = threading.Lock()
_live_frame: bytes | None = None
_live_meta: dict[str, str | float | int] = {
    "status": "idle",
    "source": "",
    "frames": 0,
    "updated_at": "",
}
_live_stop = threading.Event()
_live_thread: threading.Thread | None = None


@app.context_processor
def inject_globals() -> dict:
    return {
        "risk_colors": RISK_COLORS,
        "current_year": datetime.now().year,
        "current_user": auth.current_user(),
    }


def _form_float(name: str, default: float, low: float, high: float) -> float:
    try:
        value = float(request.form.get(name, default))
    except (TypeError, ValueError):
        value = default
    return float(min(max(value, low), high))


def _form_optional_float(name: str, low: float, high: float) -> float | None:
    raw = (request.form.get(name) or "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return float(min(max(value, low), high))


def _read_weather(source: str | None = None) -> dict:
    direction = (source or request.form.get("wind_dir", "N")).upper()
    if direction not in {"N", "NE", "E", "SE", "S", "SW", "W", "NW"}:
        direction = "N"
    return {
        "wind_speed": _form_float("wind_speed", 15, 0, 60),
        "wind_dir": direction,
        "humidity": _form_float("humidity", 40, 0, 100),
        "air_temp": _form_float("air_temp", 32, -10, 60),
        "slope": _form_float("slope", 5, 0, 60),
        "sensitivity": _form_float("sensitivity", 70, 0, 100),
    }


def _read_geo() -> dict:
    return {
        "latitude": _form_optional_float("latitude", -90, 90),
        "longitude": _form_optional_float("longitude", -180, 180),
        "altitude": _form_float("altitude", 0, 0, 10000),
    }


def _apply_ml(result: dict, weather: dict, enabled: bool) -> dict:
    """Optionally blend the ML fire probability into the risk score."""
    payload = {**result, **weather}
    probability = ml_model.predict_probability(payload) if enabled else None
    result["ml_probability"] = probability
    result["ml_enabled"] = bool(enabled and probability is not None)

    if result["ml_enabled"] and probability is not None:
        blended = ml_model.blend_risk_score(result["risk_score"], probability)
        result["cv_risk_score"] = result["risk_score"]
        result["risk_score"] = blended
        result["risk_level"] = ml_model.risk_level(blended)
        # Keep the recommendation aligned with the final level.
        from detector import _priority  # local import to avoid circular style noise
        result["priority"] = _priority(result["risk_level"])
    return result


def _store(detection: dict, weather: dict, geo: dict, original_name: str, source: str) -> int:
    user = auth.current_user()
    payload = {
        **detection,
        "original_name": original_name,
        "wind_speed": weather["wind_speed"],
        "wind_dir": weather["wind_dir"],
        "humidity": weather["humidity"],
        "air_temp": weather["air_temp"],
        "slope": weather["slope"],
        "sensitivity": weather["sensitivity"],
        "latitude": geo.get("latitude"),
        "longitude": geo.get("longitude"),
        "altitude": geo.get("altitude", 0),
        "source": source,
        "user_id": user["id"] if user else None,
    }
    detection_id = database.save_detection(payload)
    payload["id"] = detection_id
    alerts.send_alert(payload)
    return detection_id


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if auth.current_user() is not None:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        user = auth.authenticate(username, password)
        if user is None:
            flash("Invalid username or password.", "error")
            return render_template("login.html", username=username), 401

        session.clear()
        session["user_id"] = int(user["id"])
        session["username"] = user["username"]
        flash(f"Welcome back, {user['username']}.", "success")
        next_url = request.args.get("next") or url_for("dashboard")
        if not next_url.startswith("/"):
            next_url = url_for("dashboard")
        return redirect(next_url)

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if auth.current_user() is not None:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = (request.form.get("username") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm") or ""

        if len(username) < 3 or len(username) > 30 or not username.replace("_", "").isalnum():
            flash("Username must be 3-30 letters/numbers/underscores.", "error")
            return render_template("register.html", username=username), 400
        if len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
            return render_template("register.html", username=username), 400
        if password != confirm:
            flash("Passwords do not match.", "error")
            return render_template("register.html", username=username), 400
        if database.user_exists(username):
            flash("That username is already taken.", "error")
            return render_template("register.html", username=username), 400

        user_id = database.create_user(username, password)
        session.clear()
        session["user_id"] = user_id
        session["username"] = username
        flash("Account created. You are signed in.", "success")
        return redirect(url_for("dashboard"))

    return render_template("register.html")


@app.post("/logout")
def logout():
    session.clear()
    flash("Signed out.", "success")
    return redirect(url_for("index"))


# ---------------------------------------------------------------------------
# Core pages
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.post("/detect")
def detect():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        flash("Please choose a thermal image to analyze.", "error")
        return redirect(url_for("index"))
    if not is_allowed(upload.filename):
        flash("Unsupported file type. Use PNG, JPG, TIFF, BMP or WEBP.", "error")
        return redirect(url_for("index"))

    suffix = Path(secure_filename(upload.filename)).suffix.lower() or ".jpg"
    temp_path = UPLOAD_DIR / f"src_{uuid.uuid4().hex}{suffix}"
    upload.save(temp_path)

    weather = _read_weather()
    geo = _read_geo()
    use_ml = request.form.get("use_ml") == "1"
    try:
        result = analyze_image(
            temp_path,
            UPLOAD_DIR,
            RESULT_DIR,
            sensitivity=weather["sensitivity"],
            wind_speed=weather["wind_speed"],
            humidity=weather["humidity"],
            air_temp=weather["air_temp"],
            slope=weather["slope"],
        )
        result = _apply_ml(result, weather, use_ml)
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("Thermal analysis failed")
        flash(f"Could not analyze that image: {exc}", "error")
        return redirect(url_for("index"))
    finally:
        temp_path.unlink(missing_ok=True)

    detection_id = _store(result, weather, geo, upload.filename, "upload")
    if result["risk_level"] in {"High", "Extreme"}:
        flash(f"{result['risk_level']} risk detected — alert logged.", "error")
    else:
        flash("Thermal frame analyzed successfully.", "success")
    return redirect(url_for("result", detection_id=detection_id))


@app.post("/detect/sample")
def detect_sample():
    if not SAMPLE_PATH.exists():
        flash("Demo frame is missing. Run: python scripts/generate_sample.py", "error")
        return redirect(url_for("index"))

    weather = {
        "wind_speed": 22.0,
        "wind_dir": "NW",
        "humidity": 28.0,
        "air_temp": 35.0,
        "slope": 12.0,
        "sensitivity": 70.0,
    }
    geo = {"latitude": 30.3165, "longitude": 78.0322, "altitude": 640.0}
    try:
        result = analyze_image(
            SAMPLE_PATH,
            UPLOAD_DIR,
            RESULT_DIR,
            sensitivity=weather["sensitivity"],
            wind_speed=weather["wind_speed"],
            humidity=weather["humidity"],
            air_temp=weather["air_temp"],
            slope=weather["slope"],
        )
        result = _apply_ml(result, weather, enabled=True)
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("Demo analysis failed")
        flash(f"Could not analyze the demo frame: {exc}", "error")
        return redirect(url_for("index"))

    detection_id = _store(result, weather, geo, "demo_thermal.jpg", "demo")
    flash("Demo thermal frame analyzed (with ML + sample GPS).", "success")
    return redirect(url_for("result", detection_id=detection_id))


@app.get("/result/<int:detection_id>")
def result(detection_id: int):
    row = database.get_detection(detection_id)
    if row is None:
        flash("That detection record no longer exists.", "error")
        return redirect(url_for("dashboard"))

    record = dict(row)
    try:
        record["hotspots"] = json.loads(record.get("hotspots") or "[]")
    except json.JSONDecodeError:
        record["hotspots"] = []
    return render_template("result.html", d=record, alert_items=alerts.get_alerts(limit=8))


@app.get("/dashboard")
@auth.login_required
def dashboard():
    return render_template(
        "dashboard.html",
        stats=database.get_stats(),
        detections=database.get_detections(limit=60),
        alert_items=alerts.get_alerts(limit=12),
    )


@app.get("/map")
@auth.login_required
def map_view():
    points = [dict(row) for row in database.get_geo_detections(limit=300)]
    return render_template("map.html", points=points, stats=database.get_stats())


@app.post("/delete/<int:detection_id>")
@auth.login_required
def delete(detection_id: int):
    row = database.get_detection(detection_id)
    if row is not None:
        for key in ("original_file", "result_file"):
            filename = row[key]
            if filename:
                (UPLOAD_DIR / filename).unlink(missing_ok=True)
                (RESULT_DIR / filename).unlink(missing_ok=True)
        database.delete_detection(detection_id)
        flash("Detection record deleted.", "success")
    else:
        flash("Detection record not found.", "error")
    return redirect(url_for("dashboard"))


@app.get("/about")
def about():
    return render_template("about.html")


@app.get("/api/stats")
def api_stats():
    return jsonify(database.get_stats())


@app.get("/health")
def health():
    """Lightweight health check used by Render."""
    return jsonify({"status": "ok", "service": "skyguard"})


# ---------------------------------------------------------------------------
# Live feed (MJPEG) + capture
# ---------------------------------------------------------------------------
def _demo_live_frame(index: int) -> "cv2.typing.MatLike":
    import numpy as np

    width, height = 960, 540
    base = np.linspace(18, 70, width, dtype=np.float32)
    frame = np.tile(base, (height, 1))
    frame += np.random.default_rng(index).normal(0, 4, frame.shape).astype(np.float32)
    pulse = 0.45 + 0.35 * (1 + np.sin(index / 6.0))
    for cx, cy, sx, sy, peak in [
        (320 + index * 2 % 140, 250, 28, 32, 210),
        (620, 300 + index % 40, 50, 34, 170),
    ]:
        yy, xx = np.ogrid[:height, :width]
        blob = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        frame += blob * peak * pulse
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(frame, cv2.COLORMAP_INFERNO)


def _live_loop(source: str) -> None:
    global _live_frame
    cap = None
    use_demo = source.strip().lower() in {"", "demo", "sample"}
    index = 0
    try:
        if not use_demo:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                with _live_lock:
                    _live_meta.update(
                        status="error",
                        source=source,
                        updated_at=datetime.now().strftime("%H:%M:%S"),
                        error="Could not open the video/RTSP source.",
                    )
                return
        with _live_lock:
            _live_meta.update(status="running", source=source or "demo", error="", frames=0)
        while not _live_stop.is_set():
            if use_demo:
                frame = _demo_live_frame(index)
                ok = True
                time.sleep(0.12)
            else:
                assert cap is not None
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.2)
                    continue

            ok_jpg, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok_jpg:
                with _live_lock:
                    _live_frame = buffer.tobytes()
                    _live_meta["frames"] = int(_live_meta["frames"]) + 1
                    _live_meta["updated_at"] = datetime.now().strftime("%H:%M:%S")
            index += 1
    finally:
        if cap is not None:
            cap.release()
        with _live_lock:
            if _live_meta.get("status") != "error":
                _live_meta["status"] = "stopped"


def _start_live(source: str) -> None:
    global _live_thread
    _stop_live()
    _live_stop.clear()
    _live_thread = threading.Thread(target=_live_loop, args=(source,), daemon=True)
    _live_thread.start()


def _stop_live() -> None:
    global _live_thread
    _live_stop.set()
    if _live_thread and _live_thread.is_alive():
        _live_thread.join(timeout=1.5)
    _live_thread = None


@app.route("/live", methods=["GET", "POST"])
@auth.login_required
def live():
    if request.method == "POST":
        action = request.form.get("action", "start")
        if action == "stop":
            _stop_live()
            flash("Live feed stopped.", "success")
        else:
            source = (request.form.get("source") or "demo").strip()
            _start_live(source)
            flash("Live feed started.", "success")
        return redirect(url_for("live"))
    return render_template("live.html", meta=dict(_live_meta))


@app.get("/live/feed")
@auth.login_required
def live_feed():
    def generate():
        while True:
            with _live_lock:
                frame = _live_frame
            if frame is None:
                time.sleep(0.1)
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            time.sleep(0.1)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.post("/live/capture")
@auth.login_required
def live_capture():
    with _live_lock:
        frame = _live_frame
        source = str(_live_meta.get("source") or "live")
    if frame is None:
        flash("No live frame available yet. Start the feed first.", "error")
        return redirect(url_for("live"))

    temp_path = UPLOAD_DIR / f"live_{uuid.uuid4().hex}.jpg"
    temp_path.write_bytes(frame)
    weather = _read_weather()
    geo = _read_geo()
    use_ml = request.form.get("use_ml") == "1"
    try:
        result = analyze_image(
            temp_path,
            UPLOAD_DIR,
            RESULT_DIR,
            sensitivity=weather["sensitivity"],
            wind_speed=weather["wind_speed"],
            humidity=weather["humidity"],
            air_temp=weather["air_temp"],
            slope=weather["slope"],
        )
        result = _apply_ml(result, weather, use_ml)
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("Live frame analysis failed")
        flash(f"Could not analyze the live frame: {exc}", "error")
        return redirect(url_for("live"))
    finally:
        temp_path.unlink(missing_ok=True)

    detection_id = _store(result, weather, geo, f"live_{source}.jpg", "live")
    flash("Live frame captured and analyzed.", "success")
    return redirect(url_for("result", detection_id=detection_id))


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def too_large(_error):
    flash("That image is too large. The upload limit is 16 MB.", "error")
    return redirect(url_for("index"))


@app.errorhandler(404)
def not_found(_error):
    return (
        render_template(
            "error.html",
            code=404,
            title="Page not found",
            message="The page you were looking for does not exist.",
        ),
        404,
    )


if __name__ == "__main__":
    # Local development only. Render uses Gunicorn (see render.yaml / Procfile).
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
        threaded=True,
    )
