# SkyGuard — UAV Thermal Wildfire Detection

SkyGuard is a Flask mini-project that turns thermal imagery captured by drones/UAVs
into **heat-signature detections, a 0–100 wildfire risk score and a fire-spread
forecast** — in seconds, on ordinary hardware.

Traditional wildfire detection (ground patrols, satellite passes) is slow and
weather-dependent. A UAV with a thermal sensor can capture real-time,
high-resolution heat imagery; this app turns those frames into an actionable
alert, plots them on a map and keeps a history of every scan.

---

## Highlights

- Drag-and-drop thermal image upload (PNG, JPG, TIFF, BMP, WEBP, up to 16 MB)
- Heat-signature detection using adaptive Otsu + percentile thresholding
- Temperature estimation from sensor intensity (calibrated 10–120 °C)
- Hotspot analysis — bounding boxes, area, peak and mean temperature
- 0–100 wildfire risk score using heat, fire area, wind, humidity, ambient
  temperature and slope
- **ML fire-probability blend** (Logistic Regression trained on a synthetic
  thermal dataset) — optional per scan
- Spread forecast — estimated head-fire rate (km/h), time to reach 1 km and a
  response priority
- **GPS geotagging** + interactive Leaflet/OpenStreetMap detection map
- **Live UAV feed page** — simulated demo stream or RTSP/webcam source, with
  one-click frame capture and analysis
- **Operator login** (session auth, demo account `admin` / `admin123`) protecting
  dashboard, map, live capture and delete actions
- **High/Extreme alerting** — every alert is logged locally; optional email
  (SMTP) and SMS (Twilio) delivery via environment variables
- Monitoring dashboard with scan history, risk distribution and recent alerts
- One-click demo frame generated synthetically — no dataset or internet required
- SQLite persistence — history survives restarts; deletes clean up image files
- Unicode-safe image I/O so Windows paths with spaces work

The detector keeps the classical computer-vision pipeline as the primary signal;
the ML model adds a second probability score that can be blended in.

---

## Tech stack

| Layer      | Technology |
|------------|------------|
| Web        | Flask 3.x, Jinja2 templates |
| Vision     | OpenCV (thresholding, morphology, connected components, overlays) |
| Numerics   | NumPy |
| ML         | scikit-learn (Logistic Regression + StandardScaler), joblib |
| Storage    | SQLite (via Python's built-in `sqlite3`) |
| Auth       | Flask sessions + Werkzeug password hashing |
| Map        | Leaflet 1.9 + OpenStreetMap tiles (loaded from CDN) |
| Front end  | Vanilla HTML / CSS / JavaScript |

No Node.js, database server or API key is required. The map basemap needs an
internet connection; everything else works offline.

---

## Project structure

```
miniprojectwildlife/
├── app.py                  # Flask routes, uploads, live feed, ML wiring
├── detector.py             # Thermal CV pipeline, risk + spread model
├── database.py             # SQLite schema, migrations, users, queries
├── auth.py                 # Session login helpers and @login_required
├── ml_model.py             # Logistic Regression fire-probability model
├── alerts.py               # Local alert log + optional email/SMS dispatch
├── requirements.txt
├── scripts/
│   └── generate_sample.py  # Creates the synthetic demo frame
├── templates/
│   ├── base.html           # Shared layout / navigation
│   ├── index.html          # Upload + weather/GPS/ML inputs
│   ├── result.html         # Detection detail, map position, alert status
│   ├── dashboard.html      # History, risk distribution, recent alerts
│   ├── map.html            # Leaflet map of geotagged detections
│   ├── live.html           # MJPEG live feed and frame capture
│   ├── login.html          # Sign in
│   ├── register.html       # Create operator account
│   ├── about.html          # Project documentation
│   └── error.html
├── static/
│   ├── css/style.css
│   ├── js/main.js          # Drag-drop, preview, nav, confirmations
│   ├── samples/            # Demo thermal frame
│   ├── uploads/            # Processed "thermal view" copies (gitignored)
│   └── results/            # Annotated overlays (gitignored)
└── instance/               # Runtime state (gitignored)
    ├── wildfire.db         # SQLite database (created on first run)
    ├── fire_model.joblib   # Cached ML model (trained on first ML scan)
    └── alerts.log          # JSON-lines alert history
```

---

## Requirements

- Python 3.10 or newer (verified locally with **Python 3.13.16**)
- pip
- Windows, macOS or Linux

`requirements.txt`:

```text
Flask>=3.0,<4
numpy>=1.26
opencv-python-headless>=4.8
scikit-learn>=1.4
gunicorn>=21
```

`joblib` is installed automatically as a dependency of scikit-learn.
`opencv-python-headless` is the deployment-friendly build: it avoids the
`libGL` system library that plain `opencv-python` needs on Linux servers.

Verified locally with Flask 3.1.0, NumPy 2.5.4, OpenCV 5.1.0,
scikit-learn 1.9.1 and joblib 1.6.0.

---

## Quick start

### 1. Open the project folder

```powershell
cd "C:\Users\Deepanshu Bhardwaj\developer\miniprojectwildlife"
```

### 2. Create and activate a virtual environment (recommended)

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

If PowerShell blocks the activation script:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

or skip activation and call the venv interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\generate_sample.py
.\.venv\Scripts\python.exe app.py
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate the demo frame (optional)

A demo image is already committed at `static/samples/demo_thermal.jpg`. To
regenerate it:

```bash
python scripts/generate_sample.py
```

### 5. Run the app

```bash
python app.py
```

Open **http://127.0.0.1:5000** in a browser.

The development server listens on `127.0.0.1:5000`. Set `FLASK_DEBUG=1` if you
want Flask's auto-reload and debugger during development.

### Quickest possible run

If the packages are already installed globally, this is all you need:

```bash
python app.py
```

### Run with Docker

The image is a two-stage build: dependencies are installed in a builder stage
and only the virtualenv plus the runtime files are copied into the final
image. No compilers, pip cache or local data end up in the image.

1. Create your environment file:

   ```powershell
   Copy-Item .env.example .env
   ```

   Edit `.env` and set a strong `SECRET_KEY` and `ADMIN_PASSWORD`.

2. Build and start:

   ```bash
   docker compose up --build -d
   ```

3. Open **http://127.0.0.1:5000** and sign in with the credentials from `.env`
   (defaults are `admin` / `admin123` if you did not change them).

Useful commands:

```bash
docker compose logs -f        # follow logs
docker compose down           # stop (data volumes are kept)
docker compose down -v        # stop and delete the SQLite/uploads volumes
```

Notes:

- The container listens on **10000** (Render's default `PORT`); Compose maps it
  to host port **5000**.
- SQLite, uploads, results and the ML model live in named volumes, so they
  survive `docker compose down` and rebuilds.
- Keep **one Gunicorn worker** (configured in the Dockerfile) because the live
  feed uses an in-memory buffer.
- The `.env` file is gitignored; only `.env.example` is committed.

### Demo account

A demo operator is created automatically on first run:

| Username | Password   |
|----------|------------|
| `admin`  | `admin123` |

You can also create your own account from the **Register** page. Passwords are
stored as Werkzeug hashes, never in plain text.

On a deployed instance, set `ADMIN_USERNAME` / `ADMIN_PASSWORD` environment
variables so the seeded account does not keep the demo password.

---

## Deploy on Render

The repo ships with `render.yaml` (Blueprint) configured to build the
**Dockerfile** on Render, plus a `Procfile` for the native Python runtime.

1. Push the project to GitHub.
2. In the Render dashboard choose **New + → Blueprint** and connect the repo.
3. Apply the blueprint. When prompted, enter a strong **ADMIN_PASSWORD**
   (the username defaults to `admin`).
4. Render builds the Docker image and starts it. The first build can take a few
   minutes while OpenCV/scikit-learn wheels are installed.
5. Open the generated service URL.

The container command is:

```text
gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 8 --timeout 120
```

Render sets `PORT` (default `10000`), and the Dockerfile binds to it. `/health`
is used as the Render health check.

Prefer Render's native Python runtime instead of Docker? Change `runtime:
docker` back to `runtime: python` in `render.yaml` and restore:

```yaml
buildCommand: pip install --upgrade pip && pip install -r requirements.txt
startCommand: gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 8 --timeout 120
```

### Render caveats

- The **free plan has an ephemeral filesystem**. SQLite history, uploaded
  images, the trained ML model and the alert log reset on restart or deploy.
  For persistence, attach a paid Render Disk (or move to Postgres + object
  storage).
- Free services sleep after about 15 minutes of inactivity; the first request
  cold-starts and may be slow.
- Keep **one worker** (`--workers 1`): the live-feed demo uses an in-memory
  background thread. A real RTSP source must be reachable from Render; the
  built-in `demo` stream works without a camera.
- Set `SECRET_KEY` (the blueprint generates one) and `ADMIN_PASSWORD`.
- Optional email/SMS alert delivery uses the SMTP/Twilio environment variables
  listed in the Configuration section. Local alert logging works without them.
- The Leaflet map loads OpenStreetMap tiles from the internet; marker data is
  served by the app.

---

## Using the app

### Detect

1. Go to the **Detect** page.
2. Drag a thermal frame onto the drop zone, or click to browse.
3. Optionally adjust the weather/terrain context: wind speed, wind direction,
   humidity, air temperature, slope and detection sensitivity.
4. Optionally add the UAV position (latitude, longitude, altitude). A scan with
   coordinates appears on the detection map.
5. Leave **ML fire classifier** checked to blend the ML probability into the
   final risk score.
6. Click **Analyze frame**.

The result page shows:

- the original frame next to the annotated thermal overlay
- detected hotspots with bounding boxes, area and temperatures
- the risk gauge with a response priority
- detection confidence and the estimated spread rate / time to 1 km
- ML fire probability (when enabled)
- the GPS position (when supplied) and the alert status for High/Extreme scans

**Try demo frame** analyzes the bundled synthetic frame with preset weather, ML
enabled and a sample GPS position at Dehradun.

### Live UAV feed

Open **Live feed** (sign-in required):

- **Start demo feed** — a simulated thermal stream, no camera required.
- **Connect a source** — enter `rtsp://...`, a video file path, or a webcam
  index such as `0`.
- The page streams MJPEG frames, shows the frame count and last update time.
- **Capture current frame** analyzes the latest frame with the weather, GPS and
  ML settings on the page, then opens the result.
- **Stop feed** ends the background capture thread.

### Map

**Map** (sign-in required) plots every detection that has latitude/longitude as
a risk-coloured Leaflet marker. Pins link to their result pages. The basemap
tiles and Leaflet assets are loaded from CDNs, so an internet connection is
needed to see the map background; the app itself and its data stay local.

### Dashboard and alerts

**Dashboard** (sign-in required) shows total scans, high/extreme counts, average
risk, average hotspot area, geotagged count, the latest 60 detections, the risk
distribution and the newest alerts. Records can be opened or deleted; deleting a
record also removes its generated images.

### Operator accounts

- `/login` and `/register` are public.
- `/dashboard`, `/map`, `/live`, `/live/feed`, `/live/capture` and
  `/delete/<id>` require a signed-in session.
- Anonymous visitors are redirected to `/login?next=...`.
- `/logout` clears the session.

---

## HTTP routes

| Method | Path                     | Auth   | Purpose |
|--------|--------------------------|--------|---------|
| GET    | `/`                      | Public | Upload form / home page |
| POST   | `/detect`                | Public | Analyze an uploaded frame |
| POST   | `/detect/sample`         | Public | Analyze the bundled demo frame (ML on) |
| GET    | `/result/<detection_id>` | Public | Detection detail page |
| GET    | `/dashboard`             | Login  | History, stats and alerts |
| GET    | `/map`                   | Login  | Geotagged detection map |
| POST   | `/delete/<detection_id>` | Login  | Delete a record and its images |
| GET    | `/live`                  | Login  | Live feed page |
| POST   | `/live`                  | Login  | Start/stop the feed (`action=start|stop`) |
| GET    | `/live/feed`             | Login  | MJPEG stream |
| POST   | `/live/capture`          | Login  | Analyze the current live frame |
| GET    | `/login`                 | Public | Sign-in form / submit |
| GET    | `/register`              | Public | Registration form / submit |
| POST   | `/logout`                | Public | Clear the session |
| GET    | `/about`                 | Public | Project notes page |
| GET    | `/api/stats`             | Public | Aggregate statistics as JSON |

Errors: `404` renders the custom error page; `413` (file over 16 MB) redirects
back to the upload page with a message.

---

## API

### `POST /detect` (multipart/form-data)

| Field         | Type   | Default | Meaning |
|---------------|--------|---------|---------|
| `image`       | file   | —       | Thermal frame (required) |
| `wind_speed`  | float  | 15      | km/h, 0–60 |
| `wind_dir`    | string | N       | N, NE, E, SE, S, SW, W, NW |
| `humidity`    | float  | 40      | %, 0–100 |
| `air_temp`    | float  | 32      | °C, −10–60 |
| `slope`       | float  | 5       | %, 0–60 |
| `sensitivity` | float  | 70      | 0–100 |
| `latitude`    | float  | —       | −90 to 90 (optional) |
| `longitude`   | float  | —       | −180 to 180 (optional) |
| `altitude`    | float  | 0       | metres, 0–10000 |
| `use_ml`      | string | —       | `1` enables the ML blend |

The response is a `302` redirect to `/result/<id>`, matching the browser flow.
Out-of-range numeric values are clamped; a blank latitude/longitude means the
scan is not geotagged. No sign-in is required to analyze an upload.

Example with `curl`:

```bash
curl -X POST http://127.0.0.1:5000/detect \
  -F "image=@static/samples/demo_thermal.jpg" \
  -F "wind_speed=22" -F "wind_dir=NW" -F "humidity=28" \
  -F "air_temp=35" -F "slope=12" -F "sensitivity=70" \
  -F "latitude=30.3165" -F "longitude=78.0322" -F "altitude=640" \
  -F "use_ml=1"
```

### `POST /live/capture` (login required)

Accepts the same weather/GPS/ML fields (`wind_speed`, `humidity`, `air_temp`,
`slope`, `latitude`, `longitude`, `use_ml`); `sensitivity` defaults to 70 and
`wind_dir` to `N`. Analyzes the latest frame and redirects to its result page.

### `GET /api/stats`

Returns aggregate dashboard statistics as JSON:

```json
{
  "total": 2,
  "high_risk": 2,
  "extreme": 1,
  "avg_risk": 76.5,
  "avg_area": 2.14,
  "total_hotspots": 9,
  "geo_count": 2,
  "distribution": [
    {"level": "Low", "count": 0, "pct": 0},
    {"level": "Moderate", "count": 0, "pct": 0},
    {"level": "High", "count": 1, "pct": 50},
    {"level": "Extreme", "count": 1, "pct": 50}
  ]
}
```

---

## How detection works

1. **Preprocess** — the frame is decoded (including 16-bit TIFF), normalised to
   8-bit, and converted to grayscale. Grayscale `0 → 10 °C`, `255 → 120 °C`.
2. **Segment** — a hot-pixel mask is built from
   `max(Otsu threshold, percentile threshold)`, clamped to `[150, 250]`.
   The sensitivity slider moves the percentile between 99.5 (only extreme heat)
   and 95.0 (faint warm patches). Morphological opening/closing removes noise.
   A nearly flat frame (standard deviation < 3) is treated as having no fire.
3. **Analyse** — connected components above a minimum area become hotspots with
   bounding boxes, area %, and peak/mean temperatures. Up to 8 hotspots are
   reported.
4. **Score** — the CV risk model weights heat (34%), fire area (25%), wind (15%),
   dryness (11%), ambient heat (8%) and slope (7%). If no hotspot is found, a
   low weather-only background score is used instead.
5. **Blend (optional)** — when ML is enabled, the final score becomes
   `0.6 × CV score + 0.4 × ML probability × 100`, and the risk level and
   priority are recomputed from the blended score.
6. **Predict** — a simplified head-fire rate scales with wind, humidity, slope
   and fire intensity; `eta_1km = 60 / rate` minutes.
7. **Store** — results, GPS and ML metadata are written to SQLite; High/Extreme
   scans also trigger the alert log.

### Risk bands

| Score | Level    | Recommended action |
|-------|----------|--------------------|
| 0–24  | Low      | Continue routine patrol |
| 25–49 | Moderate | Increase UAV monitoring frequency |
| 50–74 | High     | Dispatch suppression team, monitor every 5 min |
| 75–100| Extreme  | Immediate alert, aerial evacuation |

A detection is considered "high risk" in the dashboard when its score is 50 or
above (`risk_score >= 50`).

---

## ML fire classifier

`ml_model.py` trains a small, deterministic **Logistic Regression** pipeline on
synthetic samples and uses it as a second opinion:

- **Features** — `max_temp`, `hotspot_area_pct`, `hotspot_count`, `wind_speed`,
  `humidity`, `air_temp`, `slope`.
- **Training set** — 220 cool/non-fire scenes, 220 fire scenes and 120
  "warm but not fire" scenes generated with a fixed seed.
- **Pipeline** — `StandardScaler` → `LogisticRegression(max_iter=1000)`.
- **Cache** — the fitted model is saved to `instance/fire_model.joblib` on first
  use, so later scans load it instantly.
- **Blend** — `final = 0.6 * cv_score + 0.4 * probability * 100`.
- **Fallback** — if scikit-learn or joblib is unavailable, the scan still works;
  the ML score is simply `None` and the CV score is used unchanged.

The demo frame always enables ML. On uploaded scans it is opt-in via the
checkbox (`use_ml=1`).

To retrain from scratch, delete the cached model and run an ML-enabled scan:

```powershell
Remove-Item instance\fire_model.joblib
```

---

## Alerting

For every **High** or **Extreme** detection, `alerts.py` appends a JSON line to
`instance/alerts.log`. This always works offline and powers the "Recent alerts"
panel on the dashboard and the alert note on the result page.

Optional outbound delivery is enabled with environment variables:

**Email (SMTP)**

| Variable | Meaning |
|----------|---------|
| `SMTP_HOST` | SMTP server hostname |
| `SMTP_PORT` | Port (default `587`) |
| `SMTP_USER` | Login user (also used as From) |
| `SMTP_PASS` | Login password |
| `SMTP_USE_TLS` | `1` to call STARTTLS (default `1`) |
| `ALERT_EMAIL` | Recipient address |

**SMS (Twilio)**

| Variable | Meaning |
|----------|---------|
| `TWILIO_SID` | Account SID |
| `TWILIO_TOKEN` | Auth token |
| `TWILIO_FROM` | Twilio sender number |
| `ALERT_SMS` | Recipient number |

All four Twilio variables must be present for SMS. Delivery failures are logged
into the same alert log and never interrupt the scan.

Example (PowerShell):

```powershell
$env:SMTP_HOST = "smtp.gmail.com"
$env:SMTP_USER = "you@gmail.com"
$env:SMTP_PASS = "app-password"
$env:ALERT_EMAIL = "ops@example.com"
python app.py
```

---

## Configuration

| Setting | Where | Default |
|---------|-------|---------|
| Host / port | `app.py` (`app.run(...)`) | `127.0.0.1:5000` |
| Debug mode | `app.py` | `True` |
| Upload limit | `app.py` (`MAX_CONTENT_LENGTH`) | 16 MB |
| Secret key | `SECRET_KEY` environment variable | `skyguard-dev-secret` |
| Thermal range | `detector.py` (`T_MIN_C`, `T_MAX_C`) | 10–120 °C |
| Database | `database.py` (`DB_PATH`) | `instance/wildfire.db` |
| ML model cache | `ml_model.py` (`MODEL_PATH`) | `instance/fire_model.joblib` |
| Alert log | `alerts.py` (`ALERT_LOG`) | `instance/alerts.log` |
| Demo account | `database.seed_admin()` | `admin` / `admin123` |

Set a strong `SECRET_KEY` and change the demo password before exposing the app
to anyone else. The `admin` account is only seeded when it does not already
exist, so changing its password in the database persists.

---

## Database

SQLite file: `instance/wildfire.db` (created automatically on first run).

Two tables:

- **`detections`** — one row per scan: timestamp, filenames, hotspot count and
  area, temperatures, CV/ML risk score and level, priority, confidence,
  threshold, weather inputs, sensitivity, spread rate, time to 1 km, hotspot
  JSON, latitude/longitude/altitude, source (`upload`, `demo`, `live`), user id
  and ML probability/enabled flag.
- **`users`** — operator accounts: username, Werkzeug password hash, created
  timestamp.

Schema upgrades are applied automatically at startup: columns added in later
versions (`latitude`, `longitude`, `altitude`, `source`, `user_id`,
`ml_probability`, `ml_enabled`) are added to an existing database without losing
scans. A default `admin` user is seeded if missing.

To reset all local state:

```powershell
Remove-Item instance\wildfire.db
Remove-Item instance\alerts.log -ErrorAction SilentlyContinue
Remove-Item instance\fire_model.joblib -ErrorAction SilentlyContinue
Remove-Item static\uploads\* -Force -ErrorAction SilentlyContinue
Remove-Item static\results\* -Force -ErrorAction SilentlyContinue
```

Restart the app afterwards; the schema and demo account are recreated.
Individual records can also be deleted from the dashboard UI.

---

## Local verification

The project was started and checked locally on **4 December 2026** with Python
3.13.16, Flask 3.1.0, NumPy 2.5.4, OpenCV 5.1.0, scikit-learn 1.9.1 and
joblib 1.6.0:

- `GET /` returns `200`
- `GET /dashboard` anonymously returns `302` (redirect to sign-in)
- `POST /login` with `admin` / `admin123` succeeds; `GET /dashboard` and
  `GET /map` then return `200`
- `POST /detect/sample` produces an **Extreme** blended result (CV 64.3, ML 1.0,
  final 78.6), 7 hotspots, and places a sample pin at Dehradun
- The demo live feed starts, `/live/feed` streams MJPEG (`200`), and
  `POST /live/capture` creates a **High** result (74.4, 2 hotspots)
- `GET /api/stats` reports the scans, risk distribution and `geo_count`
- Generated images land in `static/uploads/` and `static/results/`; the alert
  log appears at `instance/alerts.log`

These verification scans live only in the local `instance/` folder and are
gitignored.

---

## Troubleshooting

**`ModuleNotFoundError` for `flask`, `cv2`, `numpy` or `sklearn`**
Install the requirements into the interpreter you are using:

```bash
python -m pip install -r requirements.txt
```

**`sqlite3.OperationalError: no such table: detections` / `users`**
The database file was deleted or replaced while the server was still running.
Restart the app; `database.init_db()` recreates the schema and demo account on
startup.

**`Port 5000 is already in use`**
Stop the other process or change the port in `app.py`:

```python
app.run(debug=True, host="127.0.0.1", port=5001)
```

**The dev server keeps restarting by itself**
On some Windows setups Flask's debug reloader watches the whole Python
environment (`site-packages`), so unrelated file changes trigger reloads and
the process can exit. Start it with the reloader disabled:

```bash
python -c "from app import app; app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)"
```

**PowerShell refuses to activate the venv**
Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use
`.\.venv\Scripts\python.exe app.py` directly.

**Sign-in fails**
Use `admin` / `admin123` on a fresh database, or register a new account.
Usernames are case-insensitive and passwords must be at least 6 characters
when registering.

**The "Try demo frame" button says the demo image is missing**
Regenerate it:

```bash
python scripts/generate_sample.py
```

**Upload fails with "image too large"**
The limit is 16 MB (`MAX_CONTENT_LENGTH`). Downscale the frame or raise the
limit in `app.py`.

**A frame returns no hotspots**
The image may be flat, too dark, or the fire may be below the adaptive
threshold. Increase the sensitivity slider and re-analyze.

**The live feed will not open a source**
Check that the RTSP URL/video path is valid and reachable, or use the demo
stream. Webcam indices like `0` depend on a working camera.

**The map is blank**
Leaflet and the OpenStreetMap tiles come from CDNs; check the internet
connection or browser console. Detection pins and the rest of the app still
work offline.

**Alerts are not emailed/texted**
Outbound delivery requires the SMTP or Twilio environment variables above.
Without them, alerts are still written to `instance/alerts.log` and shown in
the UI. Check the log for `failed` entries and the error message.

**Windows path with spaces fails**
Image reads/writes use NumPy buffers instead of OpenCV's path API, so spaces
and non-ASCII characters are supported.

---

## Notes and limitations

- Temperatures are **relative** unless the UAV's radiometric calibration is
  supplied. Adjust `T_MIN_C` / `T_MAX_C` in `detector.py`.
- Hot rocks, sun-glare and warm roofs can produce false positives. A trained
  CNN/YOLO classifier is the natural upgrade.
- The ML model is trained on **synthetic** data for demonstration; it is not a
  validated fire classifier.
- The spread model is a teaching approximation, not an operational
  fire-behaviour model (e.g. Rothermel/Scott–Burgan).
- Live streaming is a single-process MJPEG demo: one shared feed, in-memory
  frames, and a daemon thread. Restarting the app clears it.
- The app is a single-process prototype: for production use a WSGI server
  (waitress/gunicorn), object storage for frames, HTTPS, CSRF protection,
  rate limiting and a real user/role model.

## Future scope

- Live RTSP / MAVLink frame ingestion direct from the UAV
- GPS geotagging from telemetry instead of manual entry
- Multi-frame tracking of fire fronts and growth rate
- SMS/email alert delivery with retries and escalation policies
- Replace classical segmentation with a trained thermal-fire detector
