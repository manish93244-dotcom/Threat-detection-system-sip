"""
alert_dispatcher.py
SQLite incident persistence, annotated evidence snapshot archiving,
multi-department threat routing, automated Gmail SMTP security alert emails
(with inline + attached JPEG evidence), and Telegram Bot API dispatch with dry-run fallback.
"""

from __future__ import annotations

import argparse
import html
import logging
import math
import platform
import re
import shutil
import smtplib
import sqlite3
import ssl
import struct
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import make_msgid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

import config

logger = logging.getLogger(__name__)

_EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_SOUND_LOCK = threading.Lock()
_LAST_SOUND_MONOTONIC: float = 0.0


def ensure_alert_sound_file(sound_path: Path | None = None) -> Path:
    """
    Create a crisp, non-harsh multi-tone tactical alert chime WAV if it does not yet exist.
    Returns the path to the WAV file.
    """
    target = Path(sound_path) if sound_path is not None else config.ALERT_SOUND_PATH
    if target.is_file() and target.stat().st_size > 1024:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = 22050
    # 4-note security alert motif (Hz, duration_sec)
    notes = [(880.0, 0.14), (1174.66, 0.14), (880.0, 0.14), (1318.51, 0.24)]
    gap_samples = int(0.03 * sample_rate)
    frames = bytearray()

    for freq, dur in notes:
        n_samples = int(dur * sample_rate)
        attack = max(1, int(0.015 * sample_rate))
        release = max(1, int(0.04 * sample_rate))
        for i in range(n_samples):
            env = 1.0
            if i < attack:
                env = i / float(attack)
            elif i > n_samples - release:
                env = max(0.0, (n_samples - i) / float(release))
            # Blend fundamental + gentle 2nd harmonic for clear speaker playback
            t = i / float(sample_rate)
            sample_val = 0.42 * env * (
                0.78 * math.sin(2.0 * math.pi * freq * t)
                + 0.22 * math.sin(2.0 * math.pi * (freq * 1.5) * t)
            )
            pcm = max(-32767, min(32767, int(sample_val * 32767)))
            frames.extend(struct.pack("<h", pcm))
        frames.extend(b"\x00\x00" * gap_samples)

    with wave.open(str(target), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))

    return target


def play_threat_alert_sound(
    force: bool = False,
    cooldown_seconds: float | None = None,
    blocking: bool = False,
) -> tuple[bool, str]:
    """
    Play a non-blocking system alert sound when a live threat is confirmed.
    Respects ALERT_SOUND_COOLDOWN_SECONDS so repeated frames do not stack audio.
    """
    global _LAST_SOUND_MONOTONIC
    cooldown = config.ALERT_SOUND_COOLDOWN_SECONDS if cooldown_seconds is None else float(cooldown_seconds)
    now = time.monotonic()

    with _SOUND_LOCK:
        if not force and (now - _LAST_SOUND_MONOTONIC) < max(0.0, cooldown):
            return False, "Audio cooldown active"
        _LAST_SOUND_MONOTONIC = now

    try:
        wav_path = ensure_alert_sound_file()
    except Exception as exc:
        wav_path = None
        logger.warning("Could not prepare alert chime WAV (%s).", exc)

    sys_name = platform.system()
    try:
        if sys_name == "Darwin":
            afplay = shutil.which("afplay") or ("/usr/bin/afplay" if Path("/usr/bin/afplay").is_file() else "")
            sound_arg = str(wav_path) if wav_path is not None else "/System/Library/Sounds/Ping.aiff"
            if afplay and Path(sound_arg).is_file():
                cmd = [afplay, "-v", "0.80", sound_arg]
                if blocking:
                    subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True, f"Played alert chime via macOS afplay ({Path(sound_arg).name})"

        elif sys_name == "Windows" and wav_path is not None:
            import winsound  # type: ignore[import-not-found]

            flags = winsound.SND_FILENAME | (0 if blocking else winsound.SND_ASYNC)
            winsound.PlaySound(str(wav_path), flags)
            return True, f"Played alert chime via winsound ({wav_path.name})"

        elif wav_path is not None:
            for player in ("paplay", "aplay", "ffplay"):
                player_bin = shutil.which(player)
                if player_bin:
                    cmd = (
                        [player_bin, "-nodisp", "-autoexit", str(wav_path)]
                        if player == "ffplay"
                        else [player_bin, str(wav_path)]
                    )
                    if blocking:
                        subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    else:
                        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return True, f"Played alert chime via {player}"

        # Terminal bell fallback
        print("\a", end="", flush=True)
        return True, "Triggered terminal bell alert fallback"
    except Exception as exc:
        logger.warning("Failed to play alert sound: %s", exc)
        return False, f"Sound playback error: {exc}"


@dataclass(frozen=True)
class IncidentRecord:
    """Immutable representation of a logged threat incident."""

    incident_id: int
    timestamp: str
    camera_zone: str
    threat_type: str
    confidence: float
    department: str
    snapshot_path: str
    dispatch_status: str
    inference_mode: str
    device: str
    email_recipient: str = ""
    email_status: str = "DRY_RUN"
    location_coords: str = ""
    maps_url: str = ""


def format_live_local_timestamp(dt: datetime | None = None) -> str:
    """Format a timezone-aware live local timestamp, e.g. '2026-12-19 18:10:00 IST (+05:30)'."""
    local_dt = (dt.astimezone() if dt is not None else datetime.now().astimezone())
    offset = local_dt.strftime("%z")
    offset_fmt = f"{offset[:3]}:{offset[3:]}" if len(offset) == 5 else offset
    tz_abbr = local_dt.tzname() or "LOCAL"
    return f"{local_dt.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr} ({offset_fmt})"


def to_local_timestamp_str(ts_str: str) -> str:
    """Convert a stored UTC timestamp string into local time; pass through if already local."""
    raw = str(ts_str or "").strip()
    if not raw:
        return format_live_local_timestamp()
    if raw.endswith(" UTC"):
        try:
            utc_dt = datetime.strptime(raw[:-4], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            return format_live_local_timestamp(utc_dt)
        except ValueError:
            return raw
    return raw


def _dms_to_decimal(dms: Any, ref: str) -> float | None:
    """Convert EXIF GPS DMS rational tuple to signed decimal degrees."""
    try:
        vals = [float(x) for x in dms]
        if len(vals) != 3:
            return None
        deg = vals[0] + vals[1] / 60.0 + vals[2] / 3600.0
        if str(ref).strip().upper() in ("S", "W"):
            deg = -deg
        return round(deg, 6)
    except Exception:
        return None


def _decimal_to_dms(deg: float) -> tuple[Any, Any, Any]:
    from PIL import TiffImagePlugin

    abs_deg = abs(float(deg))
    d = int(abs_deg)
    m_float = (abs_deg - d) * 60.0
    m = int(m_float)
    s = round((m_float - m) * 60.0, 3)
    return (
        TiffImagePlugin.IFDRational(d, 1),
        TiffImagePlugin.IFDRational(m, 1),
        TiffImagePlugin.IFDRational(int(round(s * 1000)), 1000),
    )


def extract_photo_metadata(image_path: Path) -> dict[str, str]:
    """
    Extract embedded capture timestamp (EXIF DateTimeOriginal/DateTime or file mtime)
    and embedded GPS coordinates/description from a photo file.
    """
    meta = {
        "timestamp": "",
        "timestamp_source": "live",
        "location_label": "",
        "coords": "",
        "maps_url": "",
    }
    if not image_path or not image_path.is_file():
        return meta

    try:
        from PIL import ExifTags, Image

        with Image.open(image_path) as img:
            exif = img.getexif()
            if exif:
                raw_dt = (
                    exif.get(0x9003)  # DateTimeOriginal
                    or exif.get(0x9004)  # DateTimeDigitized
                    or exif.get(0x0132)  # DateTime
                )
                if raw_dt:
                    dt_str = str(raw_dt).strip()
                    try:
                        parsed = datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S").astimezone()
                        meta["timestamp"] = format_live_local_timestamp(parsed)
                        meta["timestamp_source"] = "photo_exif"
                    except ValueError:
                        meta["timestamp"] = dt_str
                        meta["timestamp_source"] = "photo_exif"

                desc = str(exif.get(0x010E, "")).strip()  # ImageDescription
                if desc and "LOC:" in desc:
                    loc_part = desc.split("LOC:", 1)[1].split("|", 1)[0].strip()
                    if loc_part:
                        meta["location_label"] = loc_part

                try:
                    gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
                except Exception:
                    gps_ifd = None
                if gps_ifd:
                    lat_val = _dms_to_decimal(gps_ifd.get(2), str(gps_ifd.get(1, "N")))
                    lon_val = _dms_to_decimal(gps_ifd.get(4), str(gps_ifd.get(3, "E")))
                    if lat_val is not None and lon_val is not None:
                        meta["coords"] = f"{lat_val}, {lon_val}"
                        meta["maps_url"] = f"https://maps.google.com/?q={lat_val},{lon_val}"
    except Exception:
        pass

    if not meta["timestamp"]:
        try:
            mtime_dt = datetime.fromtimestamp(image_path.stat().st_mtime).astimezone()
            meta["timestamp"] = format_live_local_timestamp(mtime_dt)
            meta["timestamp_source"] = "file_mtime"
        except OSError:
            pass

    return meta


def normalize_threat_label(label: str) -> str:
    """Normalize raw model class labels and resolve threat aliases for reliable routing."""
    cleaned = re.sub(r"[\s\-]+", "_", label.strip().lower())
    return config.THREAT_LABEL_ALIASES.get(cleaned, cleaned)


def resolve_department(threat_class: str) -> str:
    """Map a detected threat class to its designated emergency response agency."""
    normalized = normalize_threat_label(threat_class)
    return config.DEPARTMENT_ROUTING.get(normalized, config.DEFAULT_DEPARTMENT)


def resolve_department_email(
    department: str,
    department_emails: dict[str, str] | None = None,
) -> str:
    """Return the configured Gmail address for a given emergency response agency."""
    directory = department_emails if department_emails is not None else config.DEPARTMENT_EMAILS
    return (
        directory.get(department)
        or directory.get(config.DEFAULT_DEPARTMENT)
        or ""
    ).strip()


def is_valid_email(address: str) -> bool:
    """Perform strict format validation on an email address."""
    return bool(_EMAIL_REGEX.match(address.strip()))


def is_monitored_threat(threat_class: str) -> bool:
    """Return True if the label is registered in DEPARTMENT_ROUTING."""
    return normalize_threat_label(threat_class) in config.DEPARTMENT_ROUTING


class AlertDispatcher:
    """
    Manages SQLite incident logging, annotated evidence snapshot storage,
    automated Gmail SMTP security alerts routed per department, and optional
    Telegram Bot API photo dispatch with safe dry-run fallback.
    """

    def __init__(
        self,
        db_path: Path = config.DB_PATH,
        evidence_dir: Path = config.EVIDENCE_DIR,
        dry_run: bool = config.DRY_RUN_ALERTS,
        email_alerts_enabled: bool = config.EMAIL_ALERTS_ENABLED,
        smtp_host: str = config.SMTP_HOST,
        smtp_port: int = config.SMTP_PORT,
        smtp_sender_email: str = config.SMTP_SENDER_EMAIL,
        smtp_app_password: str = config.SMTP_APP_PASSWORD,
        department_emails: dict[str, str] | None = None,
        telegram_bot_token: str = config.TELEGRAM_BOT_TOKEN,
        telegram_chat_id: str = config.TELEGRAM_CHAT_ID,
    ) -> None:
        self.db_path = Path(db_path)
        self.evidence_dir = Path(evidence_dir)
        self.dry_run = dry_run
        self.email_alerts_enabled = email_alerts_enabled
        self.smtp_host = smtp_host.strip()
        self.smtp_port = int(smtp_port)
        self.smtp_sender_email = smtp_sender_email.strip()
        self.smtp_app_password = smtp_app_password.strip()
        self.department_emails = dict(department_emails or config.DEPARTMENT_EMAILS)
        self.telegram_bot_token = telegram_bot_token.strip()
        self.telegram_chat_id = telegram_chat_id.strip()
        self._db_lock = threading.Lock()

        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def init_db(self) -> None:
        """Create the incidents table, auto-migrate email columns, and create query indexes."""
        with self._db_lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS incidents (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        camera_zone TEXT NOT NULL,
                        threat_type TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        department TEXT NOT NULL,
                        snapshot_path TEXT NOT NULL,
                        dispatch_status TEXT NOT NULL,
                        inference_mode TEXT NOT NULL DEFAULT 'YOLO',
                        device TEXT NOT NULL DEFAULT 'CPU',
                        email_recipient TEXT NOT NULL DEFAULT '',
                        email_status TEXT NOT NULL DEFAULT 'DRY_RUN',
                        location_coords TEXT NOT NULL DEFAULT '',
                        maps_url TEXT NOT NULL DEFAULT ''
                    );
                    """
                )

                # Safe schema migration for existing incidents.db files
                existing_cols = {
                    row["name"] for row in conn.execute("PRAGMA table_info(incidents);").fetchall()
                }
                if "email_recipient" not in existing_cols:
                    conn.execute(
                        "ALTER TABLE incidents ADD COLUMN email_recipient TEXT NOT NULL DEFAULT '';"
                    )
                if "email_status" not in existing_cols:
                    conn.execute(
                        "ALTER TABLE incidents ADD COLUMN email_status TEXT NOT NULL DEFAULT 'DRY_RUN';"
                    )
                if "location_coords" not in existing_cols:
                    conn.execute(
                        "ALTER TABLE incidents ADD COLUMN location_coords TEXT NOT NULL DEFAULT '';"
                    )
                if "maps_url" not in existing_cols:
                    conn.execute(
                        "ALTER TABLE incidents ADD COLUMN maps_url TEXT NOT NULL DEFAULT '';"
                    )

                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_incidents_timestamp ON incidents (timestamp DESC);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_incidents_department ON incidents (department);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_incidents_threat_type ON incidents (threat_type);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_incidents_camera_zone ON incidents (camera_zone);"
                )
                conn.commit()

    def save_snapshot(
        self,
        annotated_frame: np.ndarray,
        threat_type: str,
        camera_zone: str,
        timestamp_dt: datetime,
        lat: str = "",
        lon: str = "",
    ) -> Path:
        """Save an annotated JPEG snapshot into evidence_snapshots/ with live EXIF time & GPS."""
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        safe_zone = re.sub(r"[^a-zA-Z0-9_-]+", "_", camera_zone).strip("_") or "zone"
        safe_threat = normalize_threat_label(threat_type) or "threat"
        stamp = timestamp_dt.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"{stamp}_{safe_zone}_{safe_threat}.jpg"
        output_path = self.evidence_dir / filename

        success = cv2.imwrite(str(output_path), annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not success:
            raise IOError(f"OpenCV failed to write evidence snapshot to {output_path}")

        # Embed EXIF DateTimeOriginal, location description, and GPS coordinates into the JPEG
        try:
            from PIL import ExifTags, Image

            with Image.open(output_path) as pil_img:
                exif = pil_img.getexif()
                exif_dt = timestamp_dt.strftime("%Y:%m:%d %H:%M:%S")
                exif[0x9003] = exif_dt  # DateTimeOriginal
                exif[0x9004] = exif_dt  # DateTimeDigitized
                exif[0x0132] = exif_dt  # DateTime
                exif[0x010E] = f"LOC: {camera_zone} | TIME: {format_live_local_timestamp(timestamp_dt)}"
                if lat and lon:
                    try:
                        lat_f = float(lat)
                        lon_f = float(lon)
                        exif[ExifTags.IFD.GPSInfo] = {
                            1: "N" if lat_f >= 0 else "S",
                            2: _decimal_to_dms(lat_f),
                            3: "E" if lon_f >= 0 else "W",
                            4: _decimal_to_dms(lon_f),
                        }
                    except ValueError:
                        pass
                pil_img.save(output_path, format="JPEG", quality=90, exif=exif.tobytes())
        except Exception as exc:
            logger.debug("Could not embed EXIF metadata into snapshot: %s", exc)

        return output_path

    def _insert_incident(
        self,
        timestamp: str,
        camera_zone: str,
        threat_type: str,
        confidence: float,
        department: str,
        snapshot_path: str,
        dispatch_status: str,
        inference_mode: str,
        device: str,
        email_recipient: str,
        email_status: str,
        location_coords: str = "",
        maps_url: str = "",
    ) -> int:
        with self._db_lock:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO incidents (
                        timestamp, camera_zone, threat_type, confidence,
                        department, snapshot_path, dispatch_status, inference_mode,
                        device, email_recipient, email_status, location_coords, maps_url
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        timestamp,
                        camera_zone,
                        threat_type,
                        round(float(confidence), 4),
                        department,
                        snapshot_path,
                        dispatch_status,
                        inference_mode,
                        device.upper(),
                        email_recipient,
                        email_status,
                        location_coords,
                        maps_url,
                    ),
                )
                conn.commit()
                return int(cursor.lastrowid)

    def _update_channel_statuses(
        self,
        incident_id: int,
        dispatch_status: str | None = None,
        email_status: str | None = None,
    ) -> None:
        with self._db_lock:
            with self._connect() as conn:
                if dispatch_status is not None:
                    conn.execute(
                        "UPDATE incidents SET dispatch_status = ? WHERE id = ?;",
                        (dispatch_status, incident_id),
                    )
                if email_status is not None:
                    conn.execute(
                        "UPDATE incidents SET email_status = ? WHERE id = ?;",
                        (email_status, incident_id),
                    )
                conn.commit()

    def build_security_alert_email(
        self,
        record: IncidentRecord,
        snapshot_path: Path,
    ) -> EmailMessage:
        """
        Build a high-priority multipart security alert email (plain text + HTML)
        with the annotated evidence JPEG both embedded inline and attached.
        """
        threat_display = record.threat_type.replace("_", " ").upper()
        conf_pct = f"{record.confidence * 100:.1f}%"

        msg = EmailMessage()
        msg["Subject"] = (
            f"[SECURITY ALERT #{record.incident_id}] {threat_display} Detected "
            f"— {record.camera_zone} ({record.department})"
        )
        msg["From"] = self.smtp_sender_email
        msg["To"] = record.email_recipient
        msg["X-Priority"] = "1"
        msg["Importance"] = "High"

        location_line = (
            f"{record.camera_zone} ({record.location_coords})"
            if record.location_coords
            else record.camera_zone
        )
        maps_plain = f"Map Coordinates   : {record.maps_url}\n" if record.maps_url else ""

        plain_body = (
            f"AUTOMATED PUBLIC-SPACE SECURITY ALERT — INCIDENT #{record.incident_id}\n"
            f"====================================================================\n"
            f"Priority          : HIGH (Immediate Dispatch Requested)\n"
            f"Routed Department : {record.department}\n"
            f"Detected Threat   : {threat_display}\n"
            f"Confidence Score  : {conf_pct}\n"
            f"Live Location     : {location_line}\n"
            f"{maps_plain}"
            f"Local Time        : {record.timestamp}\n"
            f"Detection Engine  : {record.inference_mode} on {record.device}\n"
            f"Evidence File     : {snapshot_path.name if snapshot_path.name else 'Unavailable'}\n"
            f"====================================================================\n\n"
            f"This alert passed multi-frame temporal persistence verification.\n"
            f"Please inspect the attached annotated CCTV snapshot and initiate response protocols."
        )
        msg.set_content(plain_body)

        # Escape all values strictly before HTML interpolation
        e_id = html.escape(str(record.incident_id))
        e_dept = html.escape(record.department)
        e_threat = html.escape(threat_display)
        e_conf = html.escape(conf_pct)
        e_zone = html.escape(location_line)
        e_time = html.escape(record.timestamp)
        e_engine = html.escape(f"{record.inference_mode} on {record.device}")
        maps_row_html = (
            f"""
          <tr>
            <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;color:#64748b;">Map Pin</td>
            <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;">
              <a href="{html.escape(record.maps_url)}" style="color:#2563eb;font-weight:600;">Open Live Location in Google Maps</a>
            </td>
          </tr>"""
            if record.maps_url
            else ""
        )

        image_bytes = b""
        if snapshot_path and snapshot_path.is_file():
            try:
                image_bytes = snapshot_path.read_bytes()
            except OSError as exc:
                logger.warning("Unable to read snapshot for email attachment: %s", exc)

        cid = make_msgid(domain="sentinelwatch.local")
        cid_clean = cid.strip("<>")
        inline_img_html = (
            f"""
            <div style="margin-top:20px;">
              <p style="margin:0 0 8px 0;font-size:12px;font-weight:600;color:#475569;text-transform:uppercase;letter-spacing:0.04em;">
                Annotated CCTV Evidence Snapshot
              </p>
              <img src="cid:{cid_clean}" alt="Annotated threat evidence snapshot"
                   style="width:100%;max-width:640px;border-radius:6px;border:1px solid #cbd5e1;display:block;" />
            </div>
            """
            if image_bytes
            else ""
        )

        html_body = f"""<!doctype html>
<html>
  <body style="margin:0;padding:24px;background-color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;color:#0f172a;">
    <div style="max-width:660px;margin:0 auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;overflow:hidden;">
      <div style="background:#b91c1c;color:#ffffff;padding:18px 24px;">
        <div style="font-size:12px;font-weight:600;letter-spacing:0.06em;text-transform:uppercase;opacity:0.9;">
          Automated Public-Space Threat Detection System
        </div>
        <h1 style="margin:6px 0 0 0;font-size:20px;line-height:1.3;">
          SECURITY ALERT #{e_id}: {e_threat} DETECTED
        </h1>
      </div>
      <div style="padding:24px;">
        <p style="margin:0 0 16px 0;font-size:14px;line-height:1.5;color:#334155;">
          A verified threat event has been routed to <strong>{e_dept}</strong> after passing multi-frame persistence verification.
        </p>
        <table style="width:100%;border-collapse:collapse;font-size:13px;">
          <tr>
            <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;color:#64748b;width:36%;">Routed Department</td>
            <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;font-weight:600;color:#0f172a;">{e_dept}</td>
          </tr>
          <tr>
            <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;color:#64748b;">Detected Threat</td>
            <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;font-weight:600;color:#b91c1c;">{e_threat} ({e_conf})</td>
          </tr>
          <tr>
            <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;color:#64748b;">Live Location</td>
            <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;font-weight:600;color:#0f172a;">{e_zone}</td>
          </tr>
          {maps_row_html}
          <tr>
            <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;color:#64748b;">Local Time</td>
            <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;font-family:monospace;color:#0f172a;">{e_time}</td>
          </tr>
          <tr>
            <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;color:#64748b;">Detection Engine</td>
            <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;font-family:monospace;color:#0f172a;">{e_engine}</td>
          </tr>
        </table>
        {inline_img_html}
        <p style="margin:20px 0 0 0;font-size:12px;color:#64748b;">
          Evidence snapshot is also attached as a JPEG file for incident archiving and field dispatch.
        </p>
      </div>
    </div>
  </body>
</html>"""

        msg.add_alternative(html_body, subtype="html")

        if image_bytes:
            html_part = msg.get_payload()[1]
            html_part.add_related(
                image_bytes,
                maintype="image",
                subtype="jpeg",
                cid=cid,
                filename=snapshot_path.name,
            )
            msg.add_attachment(
                image_bytes,
                maintype="image",
                subtype="jpeg",
                filename=snapshot_path.name,
            )

        return msg

    def send_gmail_alert(
        self,
        record: IncidentRecord,
        snapshot_path: Path,
    ) -> tuple[bool, str]:
        """Deliver a security alert email via Gmail SMTP over SSL (smtp.gmail.com:465)."""
        if not self.email_alerts_enabled:
            return False, "EMAIL_ALERTS_ENABLED=False"
        if not is_valid_email(self.smtp_sender_email):
            return False, "Missing or invalid SMTP_SENDER_EMAIL"
        if not self.smtp_app_password:
            return False, "Missing SMTP_APP_PASSWORD (Gmail 16-char App Password)"
        if not is_valid_email(record.email_recipient):
            return False, f"Invalid recipient Gmail for {record.department}: '{record.email_recipient}'"

        message = self.build_security_alert_email(record=record, snapshot_path=snapshot_path)
        context = ssl.create_default_context()

        try:
            with smtplib.SMTP_SSL(
                self.smtp_host,
                self.smtp_port,
                timeout=config.SMTP_TIMEOUT_SECONDS,
                context=context,
            ) as server:
                server.login(self.smtp_sender_email, self.smtp_app_password)
                server.send_message(message)
            return True, f"Gmail alert delivered to {record.email_recipient}"
        except smtplib.SMTPAuthenticationError:
            return (
                False,
                "Gmail SMTP authentication failed — verify SMTP_SENDER_EMAIL and your 16-char Google App Password.",
            )
        except (smtplib.SMTPException, OSError) as exc:
            return False, f"Gmail SMTP error: {exc}"

    def _format_telegram_caption(self, record: IncidentRecord) -> str:
        loc = f"{record.camera_zone} ({record.location_coords})" if record.location_coords else record.camera_zone
        maps_line = f"\n<b>Map:</b> {html.escape(record.maps_url)}" if record.maps_url else ""
        return (
            f"<b>THREAT ALERT #{record.incident_id}</b>\n"
            f"<b>Agency:</b> {html.escape(record.department)}\n"
            f"<b>Email Routed:</b> {html.escape(record.email_recipient or 'N/A')}\n"
            f"<b>Threat:</b> {html.escape(record.threat_type.upper())} ({record.confidence * 100:.1f}%)\n"
            f"<b>Location:</b> {html.escape(loc)}{maps_line}\n"
            f"<b>Engine:</b> {html.escape(record.inference_mode)} on {html.escape(record.device)}\n"
            f"<b>Local Time:</b> {html.escape(record.timestamp)}"
        )

    def _print_terminal_alert(
        self,
        record: IncidentRecord,
        email_note: str = "",
        telegram_note: str = "",
    ) -> None:
        divider = "=" * 74
        loc_display = (
            f"{record.camera_zone} ({record.location_coords})"
            if record.location_coords
            else record.camera_zone
        )
        lines = [
            f"\n{divider}",
            f"[SECURITY ALERT #{record.incident_id}] EMAIL: {record.email_status} | TELEGRAM: {record.dispatch_status}",
            f"  Target Department : {record.department}",
            f"  Department Gmail  : {record.email_recipient or 'Not configured'}",
            f"  Detected Threat   : {record.threat_type.upper()} ({record.confidence * 100:.1f}%)",
            f"  Live Location     : {loc_display}",
            f"  Inference / Device: {record.inference_mode} / {record.device}",
            f"  Local Time        : {record.timestamp}",
            f"  Evidence Snapshot : {record.snapshot_path}",
        ]
        if record.maps_url:
            lines.append(f"  Google Maps       : {record.maps_url}")
        if email_note:
            lines.append(f"  Email Delivery    : {email_note}")
        if telegram_note:
            lines.append(f"  Telegram Delivery : {telegram_note}")
        lines.append(f"{divider}\n")
        print("\n".join(lines), flush=True)

    def send_telegram_photo(self, snapshot_path: Path, caption: str) -> tuple[bool, str]:
        """Dispatch an annotated snapshot to Telegram using sendPhoto."""
        if not self.telegram_bot_token or not self.telegram_chat_id:
            return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID"

        if not snapshot_path.is_file():
            return False, f"Snapshot file not found: {snapshot_path}"

        url = f"https://api.telegram.org/bot{self.telegram_bot_token}/sendPhoto"
        try:
            with snapshot_path.open("rb") as photo_file:
                response = requests.post(
                    url,
                    data={
                        "chat_id": self.telegram_chat_id,
                        "caption": caption,
                        "parse_mode": "HTML",
                    },
                    files={"photo": photo_file},
                    timeout=config.TELEGRAM_TIMEOUT_SECONDS,
                )
            if response.ok:
                return True, "Telegram photo delivered"
            return False, f"Telegram API HTTP {response.status_code}: {response.text[:200]}"
        except requests.RequestException as exc:
            return False, f"Telegram network error: {exc}"
        except OSError as exc:
            return False, f"Snapshot read error: {exc}"

    def dispatch_alert(
        self,
        annotated_frame: np.ndarray,
        threat_type: str,
        confidence: float,
        camera_zone: str,
        inference_mode: str = "YOLO",
        device: str = "CPU",
        async_delivery: bool = True,
        async_telegram: bool | None = None,
        captured_timestamp: str | None = None,
        location_coords: str = "",
        maps_url: str = "",
    ) -> IncidentRecord:
        """
        Persist an incident to SQLite, save its annotated snapshot with EXIF time & GPS,
        and dispatch agency-routed security alerts via Gmail SMTP (and optionally Telegram).
        """
        use_async = async_delivery if async_telegram is None else async_telegram
        normalized_threat = normalize_threat_label(threat_type)
        department = resolve_department(normalized_threat)
        email_recipient = resolve_department_email(department, self.department_emails)
        now_local = datetime.now().astimezone()
        timestamp_str = captured_timestamp.strip() if captured_timestamp else format_live_local_timestamp(now_local)

        loc_info = config.get_live_location()
        eff_coords = location_coords or loc_info.get("coords", "")
        eff_maps = maps_url or loc_info.get("maps_url", "")
        lat_val = loc_info.get("lat", "")
        lon_val = loc_info.get("lon", "")
        if eff_coords and "," in eff_coords:
            lat_val, lon_val = [x.strip() for x in eff_coords.split(",", 1)]

        try:
            snapshot_path = self.save_snapshot(
                annotated_frame=annotated_frame,
                threat_type=normalized_threat,
                camera_zone=camera_zone,
                timestamp_dt=now_local,
                lat=lat_val,
                lon=lon_val,
            )
            snapshot_str = str(snapshot_path)
        except Exception as exc:
            logger.error("Failed to save evidence snapshot: %s", exc)
            snapshot_path = Path("")
            snapshot_str = ""

        gmail_ready = (
            self.email_alerts_enabled
            and is_valid_email(self.smtp_sender_email)
            and bool(self.smtp_app_password)
            and is_valid_email(email_recipient)
        )
        telegram_ready = bool(self.telegram_bot_token and self.telegram_chat_id)

        email_dry_run = self.dry_run or not gmail_ready
        telegram_dry_run = self.dry_run or not telegram_ready

        initial_email_status = (
            "DISABLED"
            if not self.email_alerts_enabled
            else ("DRY_RUN" if email_dry_run else "DISPATCHING")
        )
        initial_tg_status = "DRY_RUN" if telegram_dry_run else "DISPATCHING"

        incident_id = self._insert_incident(
            timestamp=timestamp_str,
            camera_zone=camera_zone,
            threat_type=normalized_threat,
            confidence=confidence,
            department=department,
            snapshot_path=snapshot_str,
            dispatch_status=initial_tg_status,
            inference_mode=inference_mode,
            device=device,
            email_recipient=email_recipient,
            email_status=initial_email_status,
            location_coords=eff_coords,
            maps_url=eff_maps,
        )

        record = IncidentRecord(
            incident_id=incident_id,
            timestamp=timestamp_str,
            camera_zone=camera_zone,
            threat_type=normalized_threat,
            confidence=float(confidence),
            department=department,
            snapshot_path=snapshot_str,
            dispatch_status=initial_tg_status,
            inference_mode=inference_mode,
            device=device.upper(),
            email_recipient=email_recipient,
            email_status=initial_email_status,
            location_coords=eff_coords,
            maps_url=eff_maps,
        )

        if email_dry_run and telegram_dry_run:
            email_note = (
                "EMAIL_ALERTS_ENABLED=False"
                if not self.email_alerts_enabled
                else (
                    f"DRY_RUN_ALERTS=True (would send Gmail alert to {email_recipient})"
                    if self.dry_run
                    else "SMTP_SENDER_EMAIL / SMTP_APP_PASSWORD not set; fell back to DRY_RUN"
                )
            )
            tg_note = (
                "DRY_RUN_ALERTS=True"
                if self.dry_run
                else "Telegram token/chat_id not configured; fell back to DRY_RUN"
            )
            self._print_terminal_alert(record, email_note=email_note, telegram_note=tg_note)
            return record

        def _deliver_all() -> None:
            final_email_status = initial_email_status
            email_note = "DRY_RUN"
            if not email_dry_run:
                ok_mail, email_note = self.send_gmail_alert(record=record, snapshot_path=snapshot_path)
                final_email_status = "SENT" if ok_mail else "FAILED"
                self._update_channel_statuses(incident_id, email_status=final_email_status)
            elif not self.email_alerts_enabled:
                email_note = "EMAIL_ALERTS_ENABLED=False"
            else:
                email_note = "SMTP credentials not configured; fell back to DRY_RUN"

            final_tg_status = initial_tg_status
            tg_note = "DRY_RUN (Telegram not configured)"
            if not telegram_dry_run:
                caption = self._format_telegram_caption(record)
                ok_tg, tg_note = self.send_telegram_photo(snapshot_path, caption)
                final_tg_status = "SENT" if ok_tg else "FAILED"
                self._update_channel_statuses(incident_id, dispatch_status=final_tg_status)

            updated_record = IncidentRecord(
                incident_id=record.incident_id,
                timestamp=record.timestamp,
                camera_zone=record.camera_zone,
                threat_type=record.threat_type,
                confidence=record.confidence,
                department=record.department,
                snapshot_path=record.snapshot_path,
                dispatch_status=final_tg_status,
                inference_mode=record.inference_mode,
                device=record.device,
                email_recipient=record.email_recipient,
                email_status=final_email_status,
                location_coords=record.location_coords,
                maps_url=record.maps_url,
            )
            self._print_terminal_alert(updated_record, email_note=email_note, telegram_note=tg_note)

        if use_async:
            thread = threading.Thread(target=_deliver_all, daemon=True)
            thread.start()
            return record

        _deliver_all()
        statuses = self.get_incident_statuses(incident_id)
        return IncidentRecord(
            incident_id=record.incident_id,
            timestamp=record.timestamp,
            camera_zone=record.camera_zone,
            threat_type=record.threat_type,
            confidence=record.confidence,
            department=record.department,
            snapshot_path=record.snapshot_path,
            dispatch_status=statuses[0] or initial_tg_status,
            inference_mode=record.inference_mode,
            device=record.device,
            email_recipient=record.email_recipient,
            email_status=statuses[1] or initial_email_status,
            location_coords=record.location_coords,
            maps_url=record.maps_url,
        )

    def get_incident_statuses(self, incident_id: int) -> tuple[str | None, str | None]:
        with self._db_lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT dispatch_status, email_status FROM incidents WHERE id = ?;",
                    (incident_id,),
                ).fetchone()
                if not row:
                    return None, None
                return str(row["dispatch_status"]), str(row["email_status"])

    def fetch_incidents(self, limit: int = 500) -> list[dict[str, Any]]:
        """Retrieve recent incidents ordered newest-first."""
        with self._db_lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, timestamp, camera_zone, threat_type, confidence,
                           department, snapshot_path, dispatch_status, inference_mode,
                           device, email_recipient, email_status, location_coords, maps_url
                    FROM incidents
                    ORDER BY id DESC
                    LIMIT ?;
                    """,
                    (int(limit),),
                ).fetchall()
                return [dict(row) for row in rows]

    def _safe_remove_snapshot(self, snapshot_path_str: str) -> None:
        """Delete a snapshot JPEG only if it resides inside self.evidence_dir."""
        if not snapshot_path_str:
            return
        try:
            snap = Path(snapshot_path_str).resolve()
            ev_root = self.evidence_dir.resolve()
            if snap.is_file() and (snap.parent == ev_root or ev_root in snap.parents):
                snap.unlink()
        except OSError as exc:
            logger.warning("Could not delete snapshot '%s': %s", snapshot_path_str, exc)

    def delete_incident(self, incident_id: int, delete_snapshot: bool = True) -> bool:
        """Remove a single false/rumour incident from SQLite and optionally delete its snapshot."""
        return self.delete_incidents([incident_id], delete_snapshot=delete_snapshot) > 0

    def delete_incidents(self, incident_ids: list[int], delete_snapshot: bool = True) -> int:
        """Remove multiple false/rumour incidents from SQLite and optionally delete their snapshots."""
        clean_ids = sorted({int(i) for i in incident_ids})
        if not clean_ids:
            return 0

        placeholders = ",".join("?" for _ in clean_ids)
        snapshot_paths: list[str] = []
        deleted_count = 0
        with self._db_lock:
            with self._connect() as conn:
                if delete_snapshot:
                    rows = conn.execute(
                        f"SELECT snapshot_path FROM incidents WHERE id IN ({placeholders});",
                        clean_ids,
                    ).fetchall()
                    snapshot_paths = [str(r["snapshot_path"]) for r in rows if r["snapshot_path"]]

                cursor = conn.execute(
                    f"DELETE FROM incidents WHERE id IN ({placeholders});",
                    clean_ids,
                )
                deleted_count = int(cursor.rowcount)
                conn.commit()

        if delete_snapshot:
            for sp in snapshot_paths:
                self._safe_remove_snapshot(sp)
        return deleted_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Send a test security alert email to verify Gmail SMTP department routing."
    )
    parser.add_argument(
        "--threat",
        default="knife",
        help="Threat class to simulate (e.g. knife, fire, fallen_person, unattended_bag).",
    )
    parser.add_argument(
        "--zone",
        default=config.CAMERA_ZONE,
        help="Camera zone label for the test alert.",
    )
    parser.add_argument(
        "--to",
        default="",
        help="Optional override recipient Gmail address for this test.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Disable dry-run mode and send a real Gmail SMTP security alert.",
    )
    args = parser.parse_args()

    dept = resolve_department(args.threat)
    overrides = dict(config.DEPARTMENT_EMAILS)
    if args.to.strip():
        overrides[dept] = args.to.strip()

    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(test_frame, (120, 120), (520, 360), (45, 45, 235), 2)
    cv2.putText(
        test_frame,
        f"TEST ALERT: {args.threat.upper()} -> {dept}",
        (40, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    dispatcher = AlertDispatcher(
        dry_run=False if args.live else config.DRY_RUN_ALERTS,
        department_emails=overrides,
    )
    result = dispatcher.dispatch_alert(
        annotated_frame=test_frame,
        threat_type=args.threat,
        confidence=0.94,
        camera_zone=args.zone,
        inference_mode="YOLO",
        device=config.get_compute_device(),
        async_delivery=False,
    )
    print(f"Test complete -> Email Status: {result.email_status} | Recipient: {result.email_recipient}")
