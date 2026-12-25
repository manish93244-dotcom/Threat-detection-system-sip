 """
dashboard.py
Real-time Streamlit Command-Center Dashboard for the Automated Public-Space
Threat Detection & Response System.
Reads incidents.db, displays KPIs, filterable incident logs with Gmail dispatch
status, evidence snapshots, department Gmail directory, auto-refresh controls,
and interactive test video threat detection.
"""

from __future__ import annotations

import hmac
import html
import importlib
import os
import platform
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import config
from alert_dispatcher import (
    AlertDispatcher,
    IncidentRecord,
    extract_photo_metadata,
    format_live_local_timestamp,
    play_threat_alert_sound,
    to_local_timestamp_str,
)
from detector_engine import ThreatDetectorEngine

# =============================================================================
# Page Configuration & Initialization
# =============================================================================
st.set_page_config(
    page_title="Public-Space Threat Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

config.ensure_directories()
AlertDispatcher(db_path=config.DB_PATH, evidence_dir=config.EVIDENCE_DIR).init_db()


def inject_navy_neon_theme() -> None:
    """Apply a light navy blue command-center theme with glowing neon top header styling."""
    st.markdown(
        """
        <style>
        /* Main Light Navy Blue Canvas */
        .stApp {
            background:
                radial-gradient(circle at 50% -10%, rgba(0, 240, 255, 0.16), transparent 48%),
                linear-gradient(165deg, #0f2544 0%, #15325b 48%, #1a3d6e 100%);
            color: #e8f2ff;
        }

        /* Top Streamlit Chrome */
        header[data-testid="stHeader"] {
            background: rgba(12, 29, 56, 0.85);
            backdrop-filter: blur(8px);
            border-bottom: 1px solid rgba(56, 189, 248, 0.25);
        }

        /* Sidebar Light-Navy Panel */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b1d38 0%, #122c52 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.30);
        }
        section[data-testid="stSidebar"] * {
            color: #e2eeff;
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            color: #7dd3fc !important;
            text-shadow: 0 0 10px rgba(56, 189, 248, 0.45);
        }

        /* Neon Top Command Header Banner */
        .neon-hero-wrap {
            position: relative;
            background: linear-gradient(135deg, rgba(16, 40, 76, 0.92), rgba(24, 58, 105, 0.88));
            border: 1px solid rgba(56, 189, 248, 0.48);
            border-radius: 14px;
            padding: 20px 26px 18px 26px;
            margin-bottom: 18px;
            box-shadow:
                0 0 24px rgba(0, 240, 255, 0.16),
                inset 0 1px 0 rgba(186, 230, 253, 0.22);
            overflow: hidden;
        }
        .neon-top-beam {
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, transparent 0%, #00f0ff 22%, #38bdf8 50%, #60a5fa 78%, transparent 100%);
            box-shadow: 0 0 12px #00f0ff, 0 0 26px rgba(0, 240, 255, 0.8);
        }
        .neon-kicker {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #67e8f9;
            text-shadow: 0 0 8px rgba(0, 240, 255, 0.65);
            margin-bottom: 6px;
        }
        .neon-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #00f0ff;
            box-shadow: 0 0 8px #00f0ff, 0 0 16px #38bdf8;
            display: inline-block;
        }
        .neon-title {
            margin: 0;
            font-size: 2rem;
            font-weight: 800;
            line-height: 1.2;
            color: #f0f9ff;
            text-shadow:
                0 0 10px rgba(0, 240, 255, 0.72),
                0 0 26px rgba(56, 189, 248, 0.45);
        }
        .neon-meta-row {
            margin-top: 10px;
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            font-size: 12.5px;
            color: #cbd5e1;
        }
        .neon-pill {
            background: rgba(12, 31, 61, 0.75);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 999px;
            padding: 3px 11px;
            color: #bae6fd;
        }

        /* Section Subheaders with Subtle Neon Accent */
        .stApp h2, .stApp h3 {
            color: #bae6fd !important;
            text-shadow: 0 0 10px rgba(56, 189, 248, 0.30);
        }
        .stApp p, .stApp label, .stApp span, .stMarkdown {
            color: #e2eeff;
        }

        /* KPI Metric Cards with Subtle Color Accents */
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, #16335c, #1c4173);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 12px;
            padding: 14px 18px;
            box-shadow: 0 4px 18px rgba(6, 18, 38, 0.35), 0 0 14px rgba(56, 189, 248, 0.10);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 22px rgba(0, 240, 255, 0.22);
        }
        div[data-testid="stHorizontalBlock"] > div:nth-child(1) div[data-testid="stMetric"] {
            border-top: 3px solid #00f0ff;
        }
        div[data-testid="stHorizontalBlock"] > div:nth-child(2) div[data-testid="stMetric"] {
            border-top: 3px solid #a855f7;
        }
        div[data-testid="stHorizontalBlock"] > div:nth-child(3) div[data-testid="stMetric"] {
            border-top: 3px solid #34d399;
        }
        div[data-testid="stHorizontalBlock"] > div:nth-child(4) div[data-testid="stMetric"] {
            border-top: 3px solid #fb923c;
        }
        div[data-testid="stMetricLabel"] p {
            color: #93c5fd !important;
            font-weight: 600;
            text-transform: uppercase;
            font-size: 12px;
            letter-spacing: 0.05em;
        }
        div[data-testid="stMetricValue"] {
            color: #f0f9ff !important;
            text-shadow: 0 0 10px rgba(56, 189, 248, 0.45);
        }

        /* Coloured Tactical Navbar Tabs (Streamlit 1.68 React-Aria Tabs) */
        [data-testid="stTabs"] [role="tablist"] {
            background: linear-gradient(135deg, rgba(10, 25, 50, 0.88), rgba(16, 40, 76, 0.88)) !important;
            border: 1px solid rgba(56, 189, 248, 0.38) !important;
            border-radius: 14px !important;
            padding: 10px 12px !important;
            gap: 10px !important;
            box-shadow: 0 6px 24px rgba(4, 14, 32, 0.45), inset 0 1px 0 rgba(186, 230, 253, 0.16) !important;
        }
        [data-testid="stTabs"] [role="tablist"]::after {
            display: none !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"] {
            height: auto !important;
            padding: 10px 18px !important;
            border-radius: 10px !important;
            color: #e6f2ff !important;
            font-weight: 600 !important;
            letter-spacing: 0.02em !important;
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease, background 0.22s ease !important;
            overflow: hidden !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"] p {
            color: inherit !important;
            font-weight: 600 !important;
            margin: 0 !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"] .react-aria-SelectionIndicator {
            height: 3px !important;
            border-radius: 999px !important;
        }

        /* Tab 1: Electric Cyan */
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(1) {
            background: linear-gradient(135deg, rgba(14, 165, 233, 0.24), rgba(20, 48, 88, 0.94)) !important;
            border: 1px solid rgba(56, 189, 248, 0.50) !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(1):hover,
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(1)[data-hovered],
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(1)[aria-selected="true"],
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(1)[data-selected] {
            background: linear-gradient(135deg, rgba(0, 240, 255, 0.34), rgba(14, 116, 144, 0.88)) !important;
            border-color: #00f0ff !important;
            color: #ffffff !important;
            transform: translateY(-2px);
            text-shadow: 0 0 10px rgba(0, 240, 255, 0.95);
            box-shadow: 0 0 16px rgba(0, 240, 255, 0.60), 0 0 32px rgba(56, 189, 248, 0.35) !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(1)[aria-selected="true"] .react-aria-SelectionIndicator,
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(1)[data-selected] .react-aria-SelectionIndicator {
            background: #00f0ff !important;
            box-shadow: 0 0 12px #00f0ff !important;
        }

        /* Tab 2: Neon Violet */
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(2) {
            background: linear-gradient(135deg, rgba(168, 85, 247, 0.24), rgba(24, 44, 86, 0.94)) !important;
            border: 1px solid rgba(192, 132, 252, 0.50) !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(2):hover,
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(2)[data-hovered],
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(2)[aria-selected="true"],
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(2)[data-selected] {
            background: linear-gradient(135deg, rgba(168, 85, 247, 0.38), rgba(107, 33, 168, 0.85)) !important;
            border-color: #d8b4fe !important;
            color: #ffffff !important;
            transform: translateY(-2px);
            text-shadow: 0 0 10px rgba(216, 180, 254, 0.95);
            box-shadow: 0 0 16px rgba(168, 85, 247, 0.65), 0 0 32px rgba(192, 132, 252, 0.35) !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(2)[aria-selected="true"] .react-aria-SelectionIndicator,
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(2)[data-selected] .react-aria-SelectionIndicator {
            background: #d8b4fe !important;
            box-shadow: 0 0 12px #c084fc !important;
        }

        /* Tab 3: Neon Crimson / Rose (Live Webcam Monitor) */
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(3) {
            background: linear-gradient(135deg, rgba(244, 63, 94, 0.24), rgba(28, 38, 78, 0.94)) !important;
            border: 1px solid rgba(251, 113, 133, 0.50) !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(3):hover,
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(3)[data-hovered],
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(3)[aria-selected="true"],
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(3)[data-selected] {
            background: linear-gradient(135deg, rgba(244, 63, 94, 0.42), rgba(159, 18, 57, 0.85)) !important;
            border-color: #fb7185 !important;
            color: #ffffff !important;
            transform: translateY(-2px);
            text-shadow: 0 0 10px rgba(253, 164, 175, 0.95);
            box-shadow: 0 0 16px rgba(244, 63, 94, 0.70), 0 0 32px rgba(251, 113, 133, 0.38) !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(3)[aria-selected="true"] .react-aria-SelectionIndicator,
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(3)[data-selected] .react-aria-SelectionIndicator {
            background: #fb7185 !important;
            box-shadow: 0 0 12px #fb7185 !important;
        }

        /* Tab 4: Neon Mint / Emerald (Upload & Analyze Test Video / Photo) */
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(4) {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.24), rgba(18, 48, 82, 0.94)) !important;
            border: 1px solid rgba(52, 211, 153, 0.50) !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(4):hover,
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(4)[data-hovered],
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(4)[aria-selected="true"],
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(4)[data-selected] {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.38), rgba(6, 95, 70, 0.88)) !important;
            border-color: #34d399 !important;
            color: #ffffff !important;
            transform: translateY(-2px);
            text-shadow: 0 0 10px rgba(52, 211, 153, 0.95);
            box-shadow: 0 0 16px rgba(16, 185, 129, 0.65), 0 0 32px rgba(52, 211, 153, 0.35) !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(4)[aria-selected="true"] .react-aria-SelectionIndicator,
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(4)[data-selected] .react-aria-SelectionIndicator {
            background: #34d399 !important;
            box-shadow: 0 0 12px #34d399 !important;
        }

        /* Tab 5: Neon Amber / Coral (Department Gmail Routing) */
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(5) {
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.24), rgba(26, 46, 84, 0.94)) !important;
            border: 1px solid rgba(251, 146, 60, 0.50) !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(5):hover,
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(5)[data-hovered],
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(5)[aria-selected="true"],
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(5)[data-selected] {
            background: linear-gradient(135deg, rgba(249, 115, 22, 0.38), rgba(154, 52, 18, 0.85)) !important;
            border-color: #fb923c !important;
            color: #ffffff !important;
            transform: translateY(-2px);
            text-shadow: 0 0 10px rgba(253, 186, 116, 0.95);
            box-shadow: 0 0 16px rgba(249, 115, 22, 0.65), 0 0 32px rgba(251, 146, 60, 0.35) !important;
        }
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(5)[aria-selected="true"] .react-aria-SelectionIndicator,
        [data-testid="stTabs"] [data-testid="stTab"]:nth-of-type(5)[data-selected] .react-aria-SelectionIndicator {
            background: #fb923c !important;
            box-shadow: 0 0 12px #fb923c !important;
        }

        /* Clickable Buttons with Neon Hover Effect */
        button[data-testid="stBaseButton-primary"],
        button[data-testid="stBaseButton-secondary"],
        div[data-testid="stDownloadButton"] button {
            border-radius: 10px !important;
            font-weight: 600 !important;
            transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease, background 0.2s ease !important;
        }
        button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #0284c7, #0ea5e9) !important;
            border: 1px solid #38bdf8 !important;
            color: #ffffff !important;
            box-shadow: 0 0 14px rgba(14, 165, 233, 0.45) !important;
        }
        button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
            background: linear-gradient(135deg, #0ea5e9, #00f0ff) !important;
            border-color: #bae6fd !important;
            transform: translateY(-2px);
            text-shadow: 0 0 8px rgba(255, 255, 255, 0.85);
            box-shadow: 0 0 20px rgba(0, 240, 255, 0.80), 0 0 36px rgba(56, 189, 248, 0.45) !important;
        }
        button[data-testid="stBaseButton-secondary"],
        div[data-testid="stDownloadButton"] button {
            background: linear-gradient(135deg, #1a3a68, #21487f) !important;
            border: 1px solid rgba(96, 165, 250, 0.50) !important;
            color: #e8f2ff !important;
        }
        button[data-testid="stBaseButton-secondary"]:hover:not(:disabled),
        div[data-testid="stDownloadButton"] button:hover:not(:disabled) {
            background: linear-gradient(135deg, #1e4b85, #0284c7) !important;
            border-color: #00f0ff !important;
            color: #ffffff !important;
            transform: translateY(-2px);
            text-shadow: 0 0 8px rgba(0, 240, 255, 0.80);
            box-shadow: 0 0 18px rgba(0, 240, 255, 0.60), 0 0 30px rgba(56, 189, 248, 0.30) !important;
        }

        /* File Uploader Dropzone Text (Dark Blue for crisp contrast on light dropzone) */
        [data-testid="stFileUploaderDropzoneInstructions"],
        [data-testid="stFileUploaderDropzoneInstructions"] span,
        [data-testid="stFileUploaderDropzoneInstructions"] small,
        [data-testid="stFileUploaderDropzoneInstructions"] div,
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] > div > span {
            color: #0f2544 !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] svg {
            fill: #0f2544 !important;
            color: #0f2544 !important;
        }
        [data-testid="stFileUploader"] ul li,
        [data-testid="stFileUploader"] ul li span,
        [data-testid="stFileUploader"] ul li small {
            color: #0f2544 !important;
        }

        /* Alert Boxes (st.info / st.warning / st.success / st.error) Dark Blue Contrast */
        [data-testid="stAlert"],
        [data-testid="stAlert"] *,
        [data-testid="stAlertContainer"],
        [data-testid="stAlertContainer"] *,
        [data-testid="stAlertContent"],
        [data-testid="stAlertContent"] *,
        [data-testid="stAlertTitle"],
        div[role="alert"],
        div[role="alert"] * {
            color: #0f2544 !important;
        }
        [data-testid="stAlertContainer"] a {
            color: #0369a1 !important;
        }

        div[data-testid="stExpander"] {
            background: rgba(18, 44, 82, 0.75);
            border: 1px solid rgba(56, 189, 248, 0.30);
            border-radius: 10px;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(56, 189, 248, 0.30);
            border-radius: 10px;
            overflow: hidden;
        }
        input, textarea, div[data-baseweb="select"] > div {
            background-color: #11294b !important;
            color: #e8f2ff !important;
            border-color: rgba(56, 189, 248, 0.35) !important;
        }
        hr {
            border-color: rgba(56, 189, 248, 0.28) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_navy_neon_theme()


# =============================================================================
# Data Access Helpers
# =============================================================================
def load_incidents_df(db_path: Path = config.DB_PATH) -> pd.DataFrame:
    """Read all incidents from SQLite into a typed pandas DataFrame."""
    columns = [
        "id",
        "timestamp",
        "camera_zone",
        "threat_type",
        "confidence",
        "department",
        "snapshot_path",
        "dispatch_status",
        "inference_mode",
        "device",
        "email_recipient",
        "email_status",
        "location_coords",
        "maps_url",
    ]
    if not db_path.is_file():
        return pd.DataFrame(columns=columns)

    try:
        with sqlite3.connect(str(db_path), timeout=10.0) as conn:
            df = pd.read_sql_query(
                """
                SELECT id, timestamp, camera_zone, threat_type, confidence,
                       department, snapshot_path, dispatch_status, inference_mode,
                       device, email_recipient, email_status, location_coords, maps_url
                FROM incidents
                ORDER BY id DESC;
                """,
                conn,
            )
        if df.empty:
            return pd.DataFrame(columns=columns)
        df["timestamp"] = df["timestamp"].map(to_local_timestamp_str)
        return df
    except sqlite3.Error as exc:
        st.error(f"Database read error: {exc}")
        return pd.DataFrame(columns=columns)


def _get_live_email_statuses(incident_ids: list[int], db_path: Path = config.DB_PATH) -> dict[int, str]:
    """Fetch current SQLite email_status for dispatched incident IDs (tracks async DISPATCHING -> SENT)."""
    if not incident_ids or not db_path.is_file():
        return {}
    clean_ids = sorted({int(i) for i in incident_ids})
    placeholders = ",".join("?" for _ in clean_ids)
    try:
        with sqlite3.connect(str(db_path), timeout=5.0) as conn:
            rows = conn.execute(
                f"SELECT id, email_status FROM incidents WHERE id IN ({placeholders});",
                clean_ids,
            ).fetchall()
        return {int(row[0]): str(row[1]) for row in rows}
    except sqlite3.Error:
        return {}


@st.cache_resource(show_spinner="Initializing YOLO threat, pose & flame detection engines...")
def get_cached_engine(
    camera_zone: str,
    conf: float,
    persistence: int,
    cooldown: float,
    use_sahi: bool,
    dry_run: bool,
    enable_pose_fall: bool,
    enable_unhealthy_person: bool,
    enable_flame_assist: bool,
    show_non_threat_boxes: bool,
    enable_alert_sound: bool = config.ENABLE_ALERT_SOUND,
) -> ThreatDetectorEngine:
    """Cache the loaded model weights across Streamlit reruns for fast video tests."""
    return ThreatDetectorEngine(
        camera_zone=camera_zone,
        confidence_threshold=conf,
        persistence_frames=persistence,
        cooldown_seconds=cooldown,
        use_sahi=use_sahi,
        dry_run_alerts=dry_run,
        enable_pose_fall=enable_pose_fall,
        enable_unhealthy_person=enable_unhealthy_person,
        enable_flame_assist=enable_flame_assist,
        show_non_threat_boxes=show_non_threat_boxes,
        enable_alert_sound=enable_alert_sound,
    )


def _get_delete_verification_code() -> str:
    """Safely read DELETE_VERIFICATION_CODE even if Streamlit has an older cached config module."""
    return str(
        getattr(config, "DELETE_VERIFICATION_CODE", os.getenv("DELETE_VERIFICATION_CODE", "2609"))
    ).strip()


def _remove_incidents_safe(incident_ids: list[int], delete_snapshot: bool = True) -> int:
    """Delete incidents cleanly, reloading alert_dispatcher if Streamlit cached an older copy."""
    import alert_dispatcher as ad_mod

    if not hasattr(ad_mod.AlertDispatcher, "delete_incidents"):
        ad_mod = importlib.reload(ad_mod)
    dispatcher = ad_mod.AlertDispatcher(db_path=config.DB_PATH, evidence_dir=config.EVIDENCE_DIR)
    return dispatcher.delete_incidents(incident_ids, delete_snapshot=delete_snapshot)


def compute_kpis(df: pd.DataFrame) -> tuple[int, int, str, int]:
    """Return (total_threats, active_zones, most_frequent_threat, departments_alerted)."""
    if df.empty:
        return 0, 0, "None", 0
    total_threats = int(len(df))
    active_zones = int(df["camera_zone"].nunique())
    most_freq = str(df["threat_type"].mode().iloc[0]).replace("_", " ").title()
    departments_alerted = int(df["department"].nunique())
    return total_threats, active_zones, most_freq, departments_alerted


# =============================================================================
# Sidebar Controls & Filtering
# =============================================================================
st.sidebar.title("Command Controls")

active_device = config.get_compute_device().upper()
model_path, is_custom = config.resolve_model_path()
if is_custom:
    model_badge = f"{Path(model_path).name} (Custom Trained)"
elif config.USE_OPEN_VOCAB and config.OPEN_VOCAB_BAKED_PATH.is_file():
    model_badge = f"{config.OPEN_VOCAB_BAKED_PATH.name} (Offline Open-Vocab + Pose)"
elif config.USE_OPEN_VOCAB and config.THREAT_YOLOE_PATH.is_file():
    model_badge = f"{config.THREAT_YOLOE_PATH.name} (Offline Open-Vocab + Pose)"
elif config.USE_OPEN_VOCAB:
    model_badge = f"{config.OPEN_VOCAB_MODEL_NAME} (Open-Vocab 9-Class)"
else:
    model_badge = f"{Path(model_path).name} (Medium Fallback)"
gmail_configured = bool(config.SMTP_SENDER_EMAIL and config.SMTP_APP_PASSWORD)
live_loc = config.get_live_location()
default_zone_label = config.get_default_camera_zone()
live_local_now = format_live_local_timestamp()
loc_coords_txt = f" ({live_loc['coords']})" if live_loc.get("coords") else ""
st.sidebar.caption(
    f"Compute Device: **{active_device}** | Model: **{model_badge}**\n\n"
    f"Live Location: **{default_zone_label}{loc_coords_txt}**\n\n"
    f"Local Time: **{live_local_now}**\n\n"
    f"Gmail SMTP: **{'CONFIGURED' if gmail_configured else 'DRY_RUN FALLBACK'}**"
)

st.sidebar.divider()
auto_refresh = st.sidebar.toggle("Auto-Refresh Dashboard", value=False)
refresh_seconds = st.sidebar.select_slider(
    "Refresh Interval (seconds)",
    options=[3, 5, 10, 30],
    value=5,
    disabled=not auto_refresh,
)

if st.sidebar.button("Refresh Now", use_container_width=True):
    st.rerun()

df_all = load_incidents_df()

st.sidebar.divider()
st.sidebar.subheader("Incident Filters")

all_departments = sorted(df_all["department"].dropna().unique().tolist()) if not df_all.empty else []
all_threats = sorted(df_all["threat_type"].dropna().unique().tolist()) if not df_all.empty else []
all_zones = sorted(df_all["camera_zone"].dropna().unique().tolist()) if not df_all.empty else []

selected_departments = st.sidebar.multiselect(
    "Department", options=all_departments, default=all_departments
)
selected_threats = st.sidebar.multiselect(
    "Threat Type", options=all_threats, default=all_threats
)
selected_zones = st.sidebar.multiselect(
    "Camera Zone", options=all_zones, default=all_zones
)
min_conf_filter = st.sidebar.slider("Minimum Confidence", 0.0, 1.0, 0.0, 0.05)

df_filtered = df_all.copy()
if not df_filtered.empty:
    if selected_departments:
        df_filtered = df_filtered[df_filtered["department"].isin(selected_departments)]
    if selected_threats:
        df_filtered = df_filtered[df_filtered["threat_type"].isin(selected_threats)]
    if selected_zones:
        df_filtered = df_filtered[df_filtered["camera_zone"].isin(selected_zones)]
    df_filtered = df_filtered[df_filtered["confidence"] >= min_conf_filter]

# =============================================================================
# Main Header & KPI Metrics
# =============================================================================
alert_mode_label = "DRY-RUN MODE" if config.DRY_RUN_ALERTS else "LIVE GMAIL + TELEGRAM"
st.markdown(
    f"""
    <div class="neon-hero-wrap">
      <div class="neon-top-beam"></div>
      <div class="neon-kicker">
        <span class="neon-dot"></span>
        TACTICAL AI SURVEILLANCE · ACTIVE MONITORING
      </div>
      <h1 class="neon-title">Public-Space Threat Detection &amp; Response Command Center</h1>
      <div class="neon-meta-row">
        <span class="neon-pill">Location: {html.escape(default_zone_label)}</span>
        <span class="neon-pill">SQLite: {html.escape(config.DB_PATH.name)}</span>
        <span class="neon-pill">Vault: {html.escape(config.EVIDENCE_DIR.name)}/</span>
        <span class="neon-pill">Mode: {html.escape(alert_mode_label)}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

total_threats, active_zones, most_freq_threat, depts_alerted = compute_kpis(df_filtered)

kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
kpi_col1.metric("Total Threats", f"{total_threats:,}")
kpi_col2.metric("Active Zones", f"{active_zones:,}")
kpi_col3.metric("Most Frequent Threat", most_freq_threat)
kpi_col4.metric("Departments Alerted", f"{depts_alerted:,}")

st.divider()

# =============================================================================
# Main Workspace Tabs
# =============================================================================
tab_incidents, tab_evidence, tab_webcam, tab_video, tab_gmail = st.tabs(
    [
        "Incident Log & Analytics",
        "Evidence Snapshots",
        "Live Webcam Monitor",
        "Upload & Analyze Test Video / Photo",
        "Department Gmail Routing",
    ]
)

# --- Tab 1: Incident Log & Analytics ---
with tab_incidents:
    if df_filtered.empty:
        st.info(
            "No incidents match the active filters yet. Start `detector_engine.py` on your webcam "
            "or run a test video in the 'Upload & Analyze Test Video' tab to log threats."
        )
    else:
        chart_left, chart_right = st.columns(2)
        with chart_left:
            st.subheader("Alerts by Department")
            dept_counts = df_filtered["department"].value_counts()
            st.bar_chart(dept_counts)
        with chart_right:
            st.subheader("Alerts by Threat Type")
            threat_counts = df_filtered["threat_type"].value_counts()
            st.bar_chart(threat_counts)

        st.subheader("Filterable Incident Ledger")
        display_df = df_filtered.copy()
        display_df["confidence"] = (display_df["confidence"] * 100).map("{:.1f}%".format)
        st.dataframe(
            display_df[
                [
                    "id",
                    "timestamp",
                    "camera_zone",
                    "threat_type",
                    "confidence",
                    "department",
                    "email_recipient",
                    "email_status",
                    "location_coords",
                    "inference_mode",
                    "device",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        csv_bytes = df_filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export Filtered Incidents (CSV)",
            data=csv_bytes,
            file_name="threat_incidents_export.csv",
            mime="text/csv",
        )

# --- Tab 2: Evidence Snapshots ---
with tab_evidence:
    st.subheader("Annotated Evidence Snapshots")
    if df_filtered.empty:
        st.info("No evidence snapshots available for the current filters.")
    else:
        with st.expander("Bulk Remove False / Rumour Snapshots (Verification Required)", expanded=False):
            option_map = {
                f"#{int(r['id'])} · {str(r['threat_type']).upper()} ({r['confidence'] * 100:.1f}%) — {r['timestamp']}": int(r["id"])
                for _, r in df_filtered.iterrows()
            }
            selected_labels = st.multiselect(
                "Select false or rumour incidents to remove",
                options=list(option_map.keys()),
            )
            also_delete_files = st.checkbox(
                "Also delete JPEG snapshot files from disk", value=True, key="bulk_del_files"
            )
            bulk_code = st.text_input(
                "Enter Verification Code to confirm removal",
                type="password",
                placeholder="Enter verification code",
                key="bulk_del_code",
            )
            if st.button(
                "Remove Selected False Threats",
                type="primary",
                disabled=not selected_labels,
                key="bulk_del_btn",
            ):
                if not hmac.compare_digest(bulk_code.strip(), _get_delete_verification_code()):
                    st.error("Invalid verification code. Deletion denied.")
                else:
                    ids_to_remove = [option_map[lbl] for lbl in selected_labels]
                    removed = _remove_incidents_safe(ids_to_remove, delete_snapshot=also_delete_files)
                    st.success(f"Verified and removed {removed} false/rumour incident(s).")
                    st.rerun()

        max_gallery = st.slider("Snapshots to Display", 3, 30, 9, step=3)
        subset = df_filtered.head(max_gallery)
        cols = st.columns(3)

        for idx, (_, row) in enumerate(subset.iterrows()):
            col = cols[idx % 3]
            row_id = int(row["id"])
            snap_path = Path(str(row["snapshot_path"]))
            photo_meta = extract_photo_metadata(snap_path) if snap_path.is_file() else {}
            display_time = (
                photo_meta.get("timestamp")
                if photo_meta.get("timestamp_source") == "photo_exif"
                else str(row["timestamp"])
            )
            display_loc = photo_meta.get("location_label") or str(row["camera_zone"])
            coords = photo_meta.get("coords") or str(row.get("location_coords") or "")
            maps_url = photo_meta.get("maps_url") or str(row.get("maps_url") or "")
            loc_line = f"{display_loc} ({coords})" if coords else display_loc
            map_md = f" · [Map]({maps_url})" if maps_url else ""
            with col:
                if snap_path.is_file():
                    st.image(str(snap_path), use_container_width=True)
                else:
                    st.warning(f"Snapshot file missing: {snap_path.name or 'N/A'}")
                st.markdown(
                    f"**#{row_id} · {str(row['threat_type']).upper()} ({row['confidence'] * 100:.1f}%)**  \n"
                    f"Agency: `{row['department']}`  \n"
                    f"Email: `{row['email_recipient'] or 'N/A'}` (`{row['email_status']}`)  \n"
                    f"Location: {loc_line}{map_md}  \n"
                    f"Time: {display_time}"
                )

                pending_id = st.session_state.get("confirm_delete_id")
                if pending_id == row_id:
                    st.warning(f"Verification required to remove snapshot #{row_id}:")
                    entered_code = st.text_input(
                        "Verification Code",
                        type="password",
                        placeholder="Enter verification code",
                        key=f"verify_code_{row_id}",
                        label_visibility="collapsed",
                    )
                    c_yes, c_no = st.columns(2)
                    with c_yes:
                        if st.button("Confirm Remove", key=f"confirm_del_{row_id}", type="primary", use_container_width=True):
                            if hmac.compare_digest(entered_code.strip(), _get_delete_verification_code()):
                                _remove_incidents_safe([row_id], delete_snapshot=True)
                                st.session_state.pop("confirm_delete_id", None)
                                st.rerun()
                            else:
                                st.error("Invalid verification code.")
                    with c_no:
                        if st.button("Cancel", key=f"cancel_del_{row_id}", use_container_width=True):
                            st.session_state.pop("confirm_delete_id", None)
                            st.rerun()
                else:
                    if st.button("Remove False Snap", key=f"ask_del_{row_id}", use_container_width=True):
                        st.session_state["confirm_delete_id"] = row_id
                        st.rerun()

# --- Tab 3: Upload & Run Test Video / Photo ---
with tab_video:
    st.subheader("Run Detection on a Test Video or Photo")
    st.write(
        "Upload an MP4/MOV/AVI clip or a JPG/PNG photo. The system extracts embedded photo "
        "time & GPS metadata (or stamps live local time & current location), runs YOLO/SAHI + Pose + Flame "
        "detection, logs incidents to SQLite, and dispatches Gmail security alerts."
    )

    cfg_col1, cfg_col2, cfg_col3 = st.columns(3)
    with cfg_col1:
        test_zone = st.text_input("Camera Zone / Live Location", value=default_zone_label)
        test_conf = st.slider("Confidence Threshold", 0.10, 0.95, float(config.CONFIDENCE_THRESHOLD), 0.05)
    with cfg_col2:
        test_persistence = st.number_input(
            "Persistence Frames (N)", min_value=1, max_value=30, value=int(config.PERSISTENCE_FRAMES)
        )
        test_cooldown = st.number_input(
            "Alert Cooldown (sec)", min_value=1, max_value=300, value=int(config.ALERT_COOLDOWN_SECONDS)
        )
    with cfg_col3:
        test_use_sahi = st.toggle("Enable SAHI Sliced Inference", value=bool(config.USE_SAHI))
        test_pose_fall = st.toggle(
            "Enable Pose Fall Detection", value=bool(config.ENABLE_POSE_FALL_DETECTION)
        )
        test_unhealthy_person = st.toggle(
            "Enable Unhealthy / Distress Detection",
            value=bool(config.ENABLE_UNHEALTHY_PERSON_DETECTION),
        )
        test_flame_assist = st.toggle(
            "Enable Flame Flicker Assist", value=bool(config.ENABLE_FIRE_FLICKER_DETECTION)
        )
        test_show_non_threat = st.toggle(
            "Show Non-Threat Boxes", value=bool(config.SHOW_NON_THREAT_BOXES)
        )
        test_dry_run = st.toggle("Dry-Run Alerts (No Live Gmail/Telegram)", value=bool(config.DRY_RUN_ALERTS))
        test_stride = st.selectbox("Process Every Nth Frame (Video)", options=[1, 2, 3, 5], index=0)

    uploaded_file = st.file_uploader(
        "Choose a test video or photo file",
        type=["mp4", "mov", "avi", "mkv", "jpg", "jpeg", "png", "webp"],
        help="Videos and photos are processed locally on your Mac using MPS/CPU acceleration.",
    )

    # Sync dispatcher settings cleanly for this run (supports UI-entered Gmail credentials)
    sender_email = str(st.session_state.get("smtp_sender_email", config.SMTP_SENDER_EMAIL)).strip()
    app_password = str(st.session_state.get("smtp_app_password", config.SMTP_APP_PASSWORD)).strip()
    recipient_email = str(st.session_state.get("alert_recipient_email", config.DEFAULT_ALERT_RECIPIENT)).strip()
    dept_emails = {dept: (recipient_email or addr) for dept, addr in config.DEPARTMENT_EMAILS.items()}

    if uploaded_file is not None and st.button("Run Threat Detection", type="primary"):
        progress_bar = st.progress(0, text="Preparing uploaded media...")
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                suffix = (Path(uploaded_file.name).suffix or ".mp4").lower()
                is_image = suffix in {".jpg", ".jpeg", ".png", ".webp"}
                input_media_path = tmp_path / f"input{suffix}"
                input_media_path.write_bytes(uploaded_file.getbuffer())

                engine = get_cached_engine(
                    camera_zone=test_zone,
                    conf=float(test_conf),
                    persistence=int(test_persistence),
                    cooldown=float(test_cooldown),
                    use_sahi=bool(test_use_sahi),
                    dry_run=bool(test_dry_run),
                    enable_pose_fall=bool(test_pose_fall),
                    enable_unhealthy_person=bool(test_unhealthy_person),
                    enable_flame_assist=bool(test_flame_assist),
                    show_non_threat_boxes=bool(test_show_non_threat),
                    enable_alert_sound=bool(config.ENABLE_ALERT_SOUND),
                )
                engine.camera_zone = test_zone.strip() or default_zone_label
                engine.dispatcher = AlertDispatcher(
                    dry_run=bool(test_dry_run),
                    smtp_sender_email=sender_email,
                    smtp_app_password=app_password,
                    department_emails=dept_emails,
                )

                if is_image:
                    output_image_path = tmp_path / "annotated_output.jpg"
                    progress_bar.progress(30, text="Extracting photo time/GPS & detecting threats...")
                    summary = engine.process_image_file(
                        input_path=input_media_path,
                        output_path=output_image_path,
                    )
                    progress_bar.progress(100, text="Photo analysis complete.")
                    alerts = summary["alerts_triggered"]
                    coords_note = f" ({summary['coords']})" if summary.get("coords") else ""
                    st.success(
                        f"Analyzed photo ({summary['inference_mode']} on {summary['device']}). "
                        f"Location: {summary['location']}{coords_note} · "
                        f"Time ({summary['timestamp_source']}): {summary['timestamp']} · "
                        f"Alerts triggered: {len(alerts)}."
                    )
                    if summary.get("maps_url"):
                        st.markdown(f"[Open Detected Location in Google Maps]({summary['maps_url']})")

                    if output_image_path.is_file():
                        img_bytes = output_image_path.read_bytes()
                        st.image(img_bytes, use_container_width=True)
                        st.download_button(
                            label="Download Annotated Photo (JPEG)",
                            data=img_bytes,
                            file_name=f"annotated_{Path(uploaded_file.name).stem}.jpg",
                            mime="image/jpeg",
                        )
                else:
                    output_video_path = tmp_path / "annotated_output.mp4"

                    def _on_progress(current: int, total: int) -> None:
                        pct = int(min(100, (current / max(1, total)) * 100))
                        progress_bar.progress(pct, text=f"Analyzing frame {current:,} / {total:,}...")

                    summary = engine.process_video_file(
                        input_path=input_media_path,
                        output_path=output_video_path,
                        progress_callback=_on_progress,
                        frame_stride=int(test_stride),
                    )
                    progress_bar.progress(100, text="Video analysis complete.")

                    alerts = summary["alerts_triggered"]
                    st.success(
                        f"Processed {summary['processed_frames']} frames at {summary['avg_fps']} FPS "
                        f"({summary['inference_mode']} on {summary['device']}). "
                        f"Location: {engine.camera_zone} · Time: {format_live_local_timestamp()} · "
                        f"Alerts triggered: {len(alerts)}."
                    )

                    if output_video_path.is_file():
                        output_bytes = output_video_path.read_bytes()
                        st.video(output_bytes)
                        st.download_button(
                            label="Download Annotated Video (MP4)",
                            data=output_bytes,
                            file_name=f"annotated_{Path(uploaded_file.name).stem}.mp4",
                            mime="video/mp4",
                        )

                if alerts:
                    st.subheader("Alerts Dispatched During This Run")
                    alert_rows = [
                        {
                            "ID": a.incident_id,
                            "Threat": a.threat_type,
                            "Confidence": f"{a.confidence * 100:.1f}%",
                            "Department": a.department,
                            "Location": f"{a.camera_zone} ({a.location_coords})" if a.location_coords else a.camera_zone,
                            "Local Time": a.timestamp,
                            "Gmail Recipient": a.email_recipient,
                            "Email Status": a.email_status,
                            "Snapshot": a.snapshot_path,
                        }
                        for a in alerts
                    ]
                    st.dataframe(pd.DataFrame(alert_rows), use_container_width=True, hide_index=True)
                else:
                    st.info("No monitored threats met the persistence threshold in this upload.")

        except Exception as exc:
            st.error(f"Media analysis failed: {exc}")

# --- Tab 4: Department Gmail Routing Directory ---
with tab_gmail:
    st.subheader("Automated Department Gmail Alert Directory")
    st.write(
        "Each verified threat automatically triggers a high-priority HTML security alert email "
        "with the annotated CCTV evidence JPEG attached and embedded inline."
    )

    active_recipient = str(
        st.session_state.get("alert_recipient_email", config.DEFAULT_ALERT_RECIPIENT)
    ).strip() or config.DEFAULT_ALERT_RECIPIENT
    active_sender = str(
        st.session_state.get("smtp_sender_email", config.SMTP_SENDER_EMAIL)
    ).strip()
    active_password = str(
        st.session_state.get("smtp_app_password", config.SMTP_APP_PASSWORD)
    ).strip()

    routing_rows = []
    for dept, email_addr in config.DEPARTMENT_EMAILS.items():
        classes = [k for k, v in config.DEPARTMENT_ROUTING.items() if v == dept]
        routing_rows.append(
            {
                "Department": dept,
                "Assigned Gmail Address": active_recipient if active_recipient else email_addr,
                "Monitored Threat Classes": ", ".join(classes) if classes else "Fallback / Unmapped",
            }
        )
    st.dataframe(pd.DataFrame(routing_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Live Gmail SMTP Configuration")
    st.caption(
        "Enter a Gmail sender account and its 16-character Google App Password (from Google Account -> Security -> App Passwords). "
        "Saved locally to `threat_detection_system/.env` (gitignored) so both live webcam and dashboard video uploads send real emails."
    )
    g_col1, g_col2, g_col3 = st.columns(3)
    with g_col1:
        cfg_sender = st.text_input(
            "Sender Gmail (SMTP_SENDER_EMAIL)",
            value=active_sender,
            placeholder="your.sender@gmail.com",
        )
    with g_col2:
        cfg_app_pw = st.text_input(
            "16-Char Google App Password",
            value=active_password,
            type="password",
            placeholder="xxxx xxxx xxxx xxxx",
        )
    with g_col3:
        cfg_recipient = st.text_input(
            "Notification Recipient Gmail",
            value=active_recipient,
        )

    st.session_state["smtp_sender_email"] = cfg_sender.strip()
    st.session_state["smtp_app_password"] = cfg_app_pw.replace(" ", "").strip()
    st.session_state["alert_recipient_email"] = cfg_recipient.strip()

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("Save Gmail Config to .env (For Webcam & Dashboard)", use_container_width=True):
            s_email = st.session_state["smtp_sender_email"]
            a_pw = st.session_state["smtp_app_password"]
            r_email = st.session_state["alert_recipient_email"] or config.DEFAULT_ALERT_RECIPIENT
            env_path = config.BASE_DIR / ".env"
            is_live_ready = bool(s_email and a_pw)
            env_lines = [
                f'SMTP_SENDER_EMAIL="{s_email}"',
                f'SMTP_APP_PASSWORD="{a_pw}"',
                f'ALERT_RECIPIENT_EMAIL="{r_email}"',
                f'DRY_RUN_ALERTS="{"false" if is_live_ready else "true"}"',
            ]
            env_path.write_text("\n".join(env_lines) + "\n", encoding="utf-8")

            # Sync active in-memory config so sidebar & live webcam switch without requiring restart
            os.environ["SMTP_SENDER_EMAIL"] = s_email
            os.environ["SMTP_APP_PASSWORD"] = a_pw
            os.environ["ALERT_RECIPIENT_EMAIL"] = r_email
            os.environ["DRY_RUN_ALERTS"] = "false" if is_live_ready else "true"
            config.SMTP_SENDER_EMAIL = s_email
            config.SMTP_APP_PASSWORD = a_pw
            config.DEFAULT_ALERT_RECIPIENT = r_email
            for dept in list(config.DEPARTMENT_EMAILS.keys()):
                config.DEPARTMENT_EMAILS[dept] = r_email
            config.DRY_RUN_ALERTS = not is_live_ready

            if is_live_ready:
                st.session_state["wc_dry_run"] = False
                st.success(f"Saved LIVE Gmail SMTP config to `{env_path.name}`! Sidebar & Live Webcam updated.")
                st.rerun()
            else:
                st.warning(
                    "Saved `.env`, but **Sender Gmail** and **16-Char Google App Password** are required "
                    "for real emails (`DRY_RUN_ALERTS` remains enabled until both are entered)."
                )

    with btn_col2:
        if st.button("Send Test Security Alert Email Now", type="primary", use_container_width=True):
            test_dispatcher = AlertDispatcher(
                dry_run=False,
                smtp_sender_email=st.session_state["smtp_sender_email"],
                smtp_app_password=st.session_state["smtp_app_password"],
                department_emails={
                    dept: st.session_state["alert_recipient_email"]
                    for dept in config.DEPARTMENT_EMAILS
                },
            )
            sample_frame = np.zeros((360, 640, 3), dtype=np.uint8)
            test_record = IncidentRecord(
                incident_id=0,
                timestamp=format_live_local_timestamp(),
                camera_zone=default_zone_label,
                threat_type="system_test",
                confidence=1.0,
                department="Central Security Command",
                snapshot_path="",
                dispatch_status="TEST",
                inference_mode="TEST",
                device=active_device,
                email_recipient=st.session_state["alert_recipient_email"],
                email_status="DISPATCHING",
                location_coords=live_loc.get("coords", ""),
                maps_url=live_loc.get("maps_url", ""),
            )
            ok, msg = test_dispatcher.send_gmail_alert(test_record, Path(""))
            if ok:
                st.success(msg)
            else:
                st.error(msg)

# --- Tab 5: Live Webcam Monitor (No Terminal Needed) ---
with tab_webcam:
    st.subheader("Live Webcam Threat Detection")
    st.write(
        "Activate your Mac webcam or RTSP stream directly from this panel — no terminal commands needed. "
        "Detected threats pass persistence filtering, stamp live time & location, log to SQLite, and dispatch Gmail alerts."
    )

    wc_col1, wc_col2, wc_col3 = st.columns(3)
    with wc_col1:
        wc_source_raw = st.text_input(
            "Camera Source (0 = Mac Webcam or RTSP URL)",
            value=str(config.CAMERA_SOURCE),
            key="wc_source",
        )
        wc_zone = st.text_input(
            "Live Location / Zone",
            value=default_zone_label,
            key="wc_zone",
        )
        wc_conf = st.slider(
            "Confidence Threshold",
            0.10,
            0.95,
            float(config.CONFIDENCE_THRESHOLD),
            0.05,
            key="wc_conf",
        )
    with wc_col2:
        wc_persistence = st.number_input(
            "Persistence Frames (N)",
            min_value=1,
            max_value=30,
            value=int(config.PERSISTENCE_FRAMES),
            key="wc_persistence",
        )
        wc_cooldown = st.number_input(
            "Alert Cooldown (sec)",
            min_value=1,
            max_value=300,
            value=int(config.ALERT_COOLDOWN_SECONDS),
            key="wc_cooldown",
        )
        wc_use_sahi = st.toggle(
            "Enable SAHI Sliced Inference",
            value=bool(config.USE_SAHI),
            key="wc_sahi",
        )
    with wc_col3:
        wc_pose_fall = st.toggle(
            "Enable Pose Fall Detection",
            value=bool(config.ENABLE_POSE_FALL_DETECTION),
            key="wc_pose",
        )
        wc_unhealthy_person = st.toggle(
            "Enable Unhealthy / Distress Detection",
            value=bool(config.ENABLE_UNHEALTHY_PERSON_DETECTION),
            key="wc_unhealthy",
        )
        wc_flame_assist = st.toggle(
            "Enable Flame Flicker Assist",
            value=bool(config.ENABLE_FIRE_FLICKER_DETECTION),
            key="wc_flame",
        )
        wc_show_non_threat = st.toggle(
            "Show Non-Threat Boxes",
            value=bool(config.SHOW_NON_THREAT_BOXES),
            key="wc_non_threat",
        )
        wc_alert_sound = st.toggle(
            "Enable System Alert Sound",
            value=bool(config.ENABLE_ALERT_SOUND),
            key="wc_sound",
        )
        wc_dry_run = st.toggle(
            "Dry-Run Alerts (No Live Gmail/Telegram)",
            value=bool(config.DRY_RUN_ALERTS),
            key="wc_dry_run",
        )

    wc_smtp_ready = bool(sender_email and app_password)
    if wc_smtp_ready and not wc_dry_run:
        st.success(f"Live Gmail Alerts ARMED: verified threats send email from `{sender_email}` -> `{recipient_email}`.")
    elif not wc_smtp_ready:
        st.warning(
            "Email Status: **DRY_RUN FALLBACK** — go to **Department Gmail Routing** tab, enter your "
            "**Sender Gmail** + **16-Char Google App Password**, and click **Save Gmail Config** to send real emails."
        )
    else:
        st.info("Email Status: **Dry-Run Mode ON** (incidents & sound still trigger locally, but no Gmail is sent while Dry-Run toggle is on).")

    wc_btn1, wc_btn2, wc_btn3, wc_btn4 = st.columns(4)
    with wc_btn1:
        if st.button(
            "Activate Live Webcam",
            type="primary",
            use_container_width=True,
            disabled=bool(st.session_state.get("webcam_active", False)),
            key="btn_start_webcam",
        ):
            st.session_state["webcam_active"] = True
            st.rerun()
    with wc_btn2:
        if st.button(
            "Stop Live Webcam",
            type="secondary",
            use_container_width=True,
            disabled=not bool(st.session_state.get("webcam_active", False)),
            key="btn_stop_webcam",
        ):
            st.session_state["webcam_active"] = False
            st.rerun()
    with wc_btn3:
        if st.button("Test Alert Sound", use_container_width=True, key="btn_test_sound"):
            ok_snd, msg_snd = play_threat_alert_sound(force=True)
            if ok_snd:
                st.toast(msg_snd)
            else:
                st.warning(msg_snd)
    with wc_btn4:
        hud_proc = st.session_state.get("desktop_hud_proc")
        hud_running = hud_proc is not None and hud_proc.poll() is None
        if not hud_running:
            if st.button("Open Desktop HUD Window", use_container_width=True, key="btn_open_hud"):
                cmd = [
                    sys.executable,
                    str(config.BASE_DIR / "detector_engine.py"),
                    "--source",
                    wc_source_raw.strip() or "0",
                    "--zone",
                    wc_zone.strip() or default_zone_label,
                    "--conf",
                    str(float(wc_conf)),
                    "--persistence",
                    str(int(wc_persistence)),
                    "--cooldown",
                    str(float(wc_cooldown)),
                ]
                if wc_use_sahi:
                    cmd.append("--sahi")
                if not wc_pose_fall:
                    cmd.append("--no-pose")
                if not wc_unhealthy_person:
                    cmd.append("--no-unhealthy")
                if not wc_flame_assist:
                    cmd.append("--no-flame-assist")
                if wc_show_non_threat:
                    cmd.append("--show-all")
                if not wc_alert_sound:
                    cmd.append("--no-sound")
                if not wc_dry_run:
                    cmd.append("--live-alerts")
                st.session_state["desktop_hud_proc"] = subprocess.Popen(
                    cmd, cwd=str(config.BASE_DIR)
                )
                st.rerun()
        else:
            if st.button("Close Desktop HUD Window", use_container_width=True, key="btn_close_hud"):
                hud_proc.terminate()
                st.session_state["desktop_hud_proc"] = None
                st.rerun()

    if st.session_state.get("webcam_active", False):
        wc_status_slot = st.empty()
        wc_frame_slot = st.empty()
        wc_alert_slot = st.empty()

        wc_source: int | str = (
            int(wc_source_raw.strip())
            if wc_source_raw.strip().isdigit()
            else (wc_source_raw.strip() or 0)
        )
        wc_engine = get_cached_engine(
            camera_zone=wc_zone.strip() or default_zone_label,
            conf=float(wc_conf),
            persistence=int(wc_persistence),
            cooldown=float(wc_cooldown),
            use_sahi=bool(wc_use_sahi),
            dry_run=bool(wc_dry_run),
            enable_pose_fall=bool(wc_pose_fall),
            enable_unhealthy_person=bool(wc_unhealthy_person),
            enable_flame_assist=bool(wc_flame_assist),
            show_non_threat_boxes=bool(wc_show_non_threat),
            enable_alert_sound=bool(wc_alert_sound),
        )
        wc_engine.enable_alert_sound = bool(wc_alert_sound)
        wc_engine.camera_zone = wc_zone.strip() or default_zone_label
        wc_engine.dispatcher = AlertDispatcher(
            dry_run=bool(wc_dry_run),
            smtp_sender_email=sender_email,
            smtp_app_password=app_password,
            department_emails=dept_emails,
        )
        wc_engine.persistence.reset()
        wc_engine.cooldown.reset()
        wc_engine.flame_detector.reset()
        wc_engine.bag_tracker.reset()
        wc_engine.fall_velocity_tracker.reset()

        cap = None
        try:
            if isinstance(wc_source, int) and platform.system() == "Darwin":
                cap = cv2.VideoCapture(wc_source, cv2.CAP_AVFOUNDATION)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(wc_source)
            else:
                cap = cv2.VideoCapture(wc_source)

            if not cap.isOpened():
                st.session_state["webcam_active"] = False
                st.error(
                    f"Unable to open camera source '{wc_source}'. "
                    "Verify macOS Camera permission under System Settings -> Privacy & Security -> Camera."
                )
            else:
                if isinstance(wc_source, int):
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

                frame_times: deque[float] = deque(maxlen=25)
                session_alerts: list[IncidentRecord] = []
                wc_status_slot.success(
                    f"LIVE WEBCAM ACTIVE · Location: {wc_engine.camera_zone} · Device: {wc_engine.device.upper()}"
                )

                while st.session_state.get("webcam_active", False):
                    loop_t0 = time.perf_counter()
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        wc_status_slot.warning("Webcam stream ended or returned an empty frame.")
                        st.session_state["webcam_active"] = False
                        break

                    fps = (
                        1.0 / max(1e-6, sum(frame_times) / len(frame_times))
                        if frame_times
                        else 0.0
                    )
                    annotated, _, alerts = wc_engine.process_frame(
                        frame, fps=fps, async_telegram=True
                    )
                    frame_times.append(max(1e-6, time.perf_counter() - loop_t0))

                    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    wc_frame_slot.image(rgb, channels="RGB", use_container_width=True)

                    if alerts or session_alerts:
                        if alerts:
                            session_alerts.extend(alerts)
                        live_statuses = _get_live_email_statuses([a.incident_id for a in session_alerts[-10:]])
                        recent_rows = [
                            {
                                "ID": a.incident_id,
                                "Threat": a.threat_type.upper(),
                                "Confidence": f"{a.confidence * 100:.1f}%",
                                "Department": a.department,
                                "Local Time": a.timestamp,
                                "Gmail": live_statuses.get(a.incident_id, a.email_status),
                            }
                            for a in reversed(session_alerts[-10:])
                        ]
                        wc_alert_slot.dataframe(
                            pd.DataFrame(recent_rows),
                            use_container_width=True,
                            hide_index=True,
                        )
        finally:
            if cap is not None:
                cap.release()
    else:
        st.info("Click **Activate Live Webcam** above to start real-time camera monitoring inside this panel.")

# =============================================================================
# Non-Blocking Auto-Refresh Trigger
# =============================================================================
if auto_refresh and uploaded_file is None and not st.session_state.get("webcam_active", False):
    time.sleep(refresh_seconds)
    st.rerun()
