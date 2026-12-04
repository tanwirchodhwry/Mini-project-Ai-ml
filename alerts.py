"""Pluggable high-risk alerting for SkyGuard.

Every High/Extreme detection is always written to a local JSON-lines log so the
feature works offline.  If SMTP_* / ALERT_EMAIL and/or Twilio credentials are
present in the environment, the same alert is also delivered by email/SMS.
"""

from __future__ import annotations

import base64
import json
import os
import smtplib
import urllib.parse
import urllib.request
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import database

ALERT_LOG: Path = database.INSTANCE_DIR / "alerts.log"


def _append(entry: dict[str, Any]) -> None:
    ALERT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ALERT_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _send_email(entry: dict[str, Any]) -> None:
    host = os.environ["SMTP_HOST"]
    user = os.environ.get("SMTP_USER", "")
    password = os.environ.get("SMTP_PASS", "")
    recipient = os.environ["ALERT_EMAIL"]
    port = int(os.environ.get("SMTP_PORT", "587"))

    message = EmailMessage()
    message["Subject"] = f"SkyGuard {entry['risk_level']} wildfire alert · #{entry['id']}"
    message["From"] = user or "skyguard@localhost"
    message["To"] = recipient
    message.set_content(
        f"Wildfire risk: {entry['risk_level']} ({entry['risk_score']}/100)\n"
        f"Detection: #{entry['id']} — {entry['original_name']}\n"
        f"Location: {entry['latitude']}, {entry['longitude']}\n"
        f"Hotspots: {entry['hotspot_count']} / area {entry['hotspot_area_pct']}%\n"
        f"Peak temperature: {entry['max_temp']} C\n"
        f"Spread estimate: {entry['spread_kmh']} km/h\n\n"
        f"{entry['priority']}"
    )

    with smtplib.SMTP(host, port, timeout=10) as client:
        if os.environ.get("SMTP_USE_TLS", "1") == "1":
            client.starttls()
        if user and password:
            client.login(user, password)
        client.send_message(message)
    _append({"type": "email", "status": "sent", "to": recipient, "detection_id": entry["id"]})


def _send_sms(entry: dict[str, Any]) -> None:
    sid = os.environ["TWILIO_SID"]
    token = os.environ["TWILIO_TOKEN"]
    sender = os.environ["TWILIO_FROM"]
    recipient = os.environ["ALERT_SMS"]

    body = (
        f"SkyGuard {entry['risk_level']} fire alert #{entry['id']}: "
        f"{entry['hotspot_area_pct']}% hotspot area, "
        f"{entry['spread_kmh']} km/h spread. {entry['priority']}"
    )
    payload = urllib.parse.urlencode(
        {"To": recipient, "From": sender, "Body": body}
    ).encode("utf-8")
    credentials = base64.b64encode(f"{sid}:{token}".encode("utf-8")).decode("ascii")
    request = urllib.request.Request(
        f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
        data=payload,
        headers={"Authorization": f"Basic {credentials}"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        response.read()
    _append({"type": "sms", "status": "sent", "to": recipient, "detection_id": entry["id"]})


def send_alert(record: dict[str, Any]) -> bool:
    """Log (and optionally dispatch) an alert for High/Extreme detections."""
    if record.get("risk_level") not in {"High", "Extreme"}:
        return False

    entry = {
        "type": "detection",
        "status": "alerted",
        "detection_id": record.get("id"),
        "sent_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "risk_level": record.get("risk_level"),
        "risk_score": record.get("risk_score"),
        "hotspot_count": record.get("hotspot_count", 0),
        "hotspot_area_pct": record.get("hotspot_area_pct", 0),
        "max_temp": record.get("max_temp", 0),
        "spread_kmh": record.get("spread_kmh", 0),
        "latitude": record.get("latitude"),
        "longitude": record.get("longitude"),
        "original_name": record.get("original_name", "thermal_frame"),
        "priority": record.get("priority", ""),
    }
    _append(entry)

    if os.environ.get("SMTP_HOST") and os.environ.get("ALERT_EMAIL"):
        try:
            _send_email(entry)
        except Exception as exc:  # noqa: BLE001 - never break detection on alert failure
            _append({
                "type": "email",
                "status": "failed",
                "detection_id": entry["id"],
                "error": str(exc),
            })

    if all(os.environ.get(key) for key in ("TWILIO_SID", "TWILIO_TOKEN", "TWILIO_FROM", "ALERT_SMS")):
        try:
            _send_sms(entry)
        except Exception as exc:  # noqa: BLE001
            _append({
                "type": "sms",
                "status": "failed",
                "detection_id": entry["id"],
                "error": str(exc),
            })

    return True


def get_alerts(limit: int = 50) -> list[dict[str, Any]]:
    """Return the newest alert-log entries first."""
    if not ALERT_LOG.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in reversed(ALERT_LOG.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(entries) >= limit:
            break
    return entries
