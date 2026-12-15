"""
alert_dispatcher.py
SQLite incident persistence, annotated evidence snapshot archiving,
multi-department threat routing, and Telegram Bot API dispatch with dry-run fallback.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

import config

logger = logging.getLogger(__name__)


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


def normalize_threat_label(label: str) -> str:
    """Normalize raw model class labels and resolve threat aliases for reliable routing."""
    cleaned = re.sub(r"[\s\-]+", "_", label.strip().lower())
    return config.THREAT_LABEL_ALIASES.get(cleaned, cleaned)


def resolve_department(threat_class: str) -> str:
    """Map a detected threat class to its designated emergency response agency."""
    normalized = normalize_threat_label(threat_class)
    return config.DEPARTMENT_ROUTING.get(normalized, config.DEFAULT_DEPARTMENT)


def is_monitored_threat(threat_class: str) -> bool:
    """Return True if the label is registered in DEPARTMENT_ROUTING."""
    return normalize_threat_label(threat_class) in config.DEPARTMENT_ROUTING


class AlertDispatcher:
    """
    Manages SQLite incident logging, annotated evidence snapshot storage,
    and multi-department alert dispatch via Telegram Bot API or dry-run console output.
    """

    def __init__(
        self,
        db_path: Path = config.DB_PATH,
        evidence_dir: Path = config.EVIDENCE_DIR,
        dry_run: bool = config.DRY_RUN_ALERTS,
        telegram_bot_token: str = config.TELEGRAM_BOT_TOKEN,
        telegram_chat_id: str = config.TELEGRAM_CHAT_ID,
    ) -> None:
        self.db_path = Path(db_path)
        self.evidence_dir = Path(evidence_dir)
        self.dry_run = dry_run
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
        """Create the incidents table and query indexes if they do not exist."""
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
                        device TEXT NOT NULL DEFAULT 'CPU'
                    );
                    """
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
    ) -> Path:
        """Save an annotated JPEG snapshot into evidence_snapshots/."""
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        safe_zone = re.sub(r"[^a-zA-Z0-9_-]+", "_", camera_zone).strip("_") or "zone"
        safe_threat = normalize_threat_label(threat_type) or "threat"
        stamp = timestamp_dt.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"{stamp}_{safe_zone}_{safe_threat}.jpg"
        output_path = self.evidence_dir / filename

        success = cv2.imwrite(str(output_path), annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not success:
            raise IOError(f"OpenCV failed to write evidence snapshot to {output_path}")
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
    ) -> int:
        with self._db_lock:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO incidents (
                        timestamp, camera_zone, threat_type, confidence,
                        department, snapshot_path, dispatch_status, inference_mode, device
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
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
                    ),
                )
                conn.commit()
                return int(cursor.lastrowid)

    def _update_dispatch_status(self, incident_id: int, status: str) -> None:
        with self._db_lock:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE incidents SET dispatch_status = ? WHERE id = ?;",
                    (status, incident_id),
                )
                conn.commit()

    def _format_telegram_caption(
        self,
        incident_id: int,
        timestamp: str,
        camera_zone: str,
        threat_type: str,
        confidence: float,
        department: str,
        inference_mode: str,
        device: str,
    ) -> str:
        return (
            f"<b>THREAT ALERT #{incident_id}</b>\n"
            f"<b>Agency:</b> {department}\n"
            f"<b>Threat:</b> {threat_type.upper()} ({confidence * 100:.1f}%)\n"
            f"<b>Zone:</b> {camera_zone}\n"
            f"<b>Engine:</b> {inference_mode} on {device.upper()}\n"
            f"<b>Time:</b> {timestamp}"
        )

    def _print_terminal_alert(self, record: IncidentRecord, note: str = "") -> None:
        divider = "=" * 72
        lines = [
            f"\n{divider}",
            f"[DISPATCH ALERT #{record.incident_id}] STATUS: {record.dispatch_status}",
            f"  Target Department : {record.department}",
            f"  Detected Threat   : {record.threat_type.upper()} ({record.confidence * 100:.1f}%)",
            f"  Camera Zone       : {record.camera_zone}",
            f"  Inference / Device: {record.inference_mode} / {record.device}",
            f"  Timestamp (UTC)   : {record.timestamp}",
            f"  Evidence Snapshot : {record.snapshot_path}",
        ]
        if note:
            lines.append(f"  Delivery Note     : {note}")
        lines.append(f"{divider}\n")
        print("\n".join(lines), flush=True)

    def send_telegram_photo(self, snapshot_path: Path, caption: str) -> Tuple[bool, str]:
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
        async_telegram: bool = True,
    ) -> IncidentRecord:
        """
        Persist an incident to SQLite, save its annotated snapshot, and dispatch
        an agency-routed alert via Telegram or dry-run terminal output.
        """
        normalized_threat = normalize_threat_label(threat_type)
        department = resolve_department(normalized_threat)
        now_utc = datetime.now(timezone.utc)
        timestamp_str = now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")

        try:
            snapshot_path = self.save_snapshot(
                annotated_frame=annotated_frame,
                threat_type=normalized_threat,
                camera_zone=camera_zone,
                timestamp_dt=now_utc,
            )
            snapshot_str = str(snapshot_path)
        except Exception as exc:
            logger.error("Failed to save evidence snapshot: %s", exc)
            snapshot_path = Path("")
            snapshot_str = ""

        credentials_ready = bool(self.telegram_bot_token and self.telegram_chat_id)
        use_dry_run = self.dry_run or not credentials_ready
        initial_status = "DRY_RUN" if use_dry_run else "DISPATCHING"

        incident_id = self._insert_incident(
            timestamp=timestamp_str,
            camera_zone=camera_zone,
            threat_type=normalized_threat,
            confidence=confidence,
            department=department,
            snapshot_path=snapshot_str,
            dispatch_status=initial_status,
            inference_mode=inference_mode,
            device=device,
        )

        record = IncidentRecord(
            incident_id=incident_id,
            timestamp=timestamp_str,
            camera_zone=camera_zone,
            threat_type=normalized_threat,
            confidence=float(confidence),
            department=department,
            snapshot_path=snapshot_str,
            dispatch_status=initial_status,
            inference_mode=inference_mode,
            device=device.upper(),
        )

        if use_dry_run:
            note = (
                "DRY_RUN_ALERTS=True (logged to SQLite & saved snapshot)"
                if self.dry_run
                else "Telegram token/chat_id not configured; fell back to DRY_RUN"
            )
            self._print_terminal_alert(record, note=note)
            return record

        caption = self._format_telegram_caption(
            incident_id=incident_id,
            timestamp=timestamp_str,
            camera_zone=camera_zone,
            threat_type=normalized_threat,
            confidence=confidence,
            department=department,
            inference_mode=inference_mode,
            device=device,
        )

        def _deliver() -> None:
            ok, msg = self.send_telegram_photo(snapshot_path, caption)
            final_status = "SENT" if ok else "FAILED"
            self._update_dispatch_status(incident_id, final_status)
            updated_record = IncidentRecord(
                incident_id=record.incident_id,
                timestamp=record.timestamp,
                camera_zone=record.camera_zone,
                threat_type=record.threat_type,
                confidence=record.confidence,
                department=record.department,
                snapshot_path=record.snapshot_path,
                dispatch_status=final_status,
                inference_mode=record.inference_mode,
                device=record.device,
            )
            self._print_terminal_alert(updated_record, note=msg)

        if async_telegram:
            thread = threading.Thread(target=_deliver, daemon=True)
            thread.start()
            return record

        _deliver()
        return IncidentRecord(
            incident_id=record.incident_id,
            timestamp=record.timestamp,
            camera_zone=record.camera_zone,
            threat_type=record.threat_type,
            confidence=record.confidence,
            department=record.department,
            snapshot_path=record.snapshot_path,
            dispatch_status=self.get_incident_status(incident_id) or initial_status,
            inference_mode=record.inference_mode,
            device=record.device,
        )

    def get_incident_status(self, incident_id: int) -> Optional[str]:
        with self._db_lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT dispatch_status FROM incidents WHERE id = ?;",
                    (incident_id,),
                ).fetchone()
                return str(row["dispatch_status"]) if row else None

    def fetch_incidents(self, limit: int = 500) -> List[Dict[str, Any]]:
        """Retrieve recent incidents ordered newest-first."""
        with self._db_lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, timestamp, camera_zone, threat_type, confidence,
                           department, snapshot_path, dispatch_status, inference_mode, device
                    FROM incidents
                    ORDER BY id DESC
                    LIMIT ?;
                    """,
                    (int(limit),),
                ).fetchall()
                return [dict(row) for row in rows]
