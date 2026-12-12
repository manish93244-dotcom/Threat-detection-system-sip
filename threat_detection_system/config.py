"""
config.py
Centralized configuration for the Automated Public-Space Threat Detection & Response System.
Optimized for macOS Apple Silicon (PyTorch MPS) with automatic CUDA and CPU fallbacks.
Includes Gmail SMTP security alert routing per emergency department.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple, Union

import torch

# =============================================================================
# Filesystem Paths
# =============================================================================
BASE_DIR: Path = Path(__file__).resolve().parent
MODELS_DIR: Path = BASE_DIR / "models"
EVIDENCE_DIR: Path = BASE_DIR / "evidence_snapshots"
DB_PATH: Path = BASE_DIR / "incidents.db"

CUSTOM_MODEL_PATH: Path = MODELS_DIR / "best.pt"
FALLBACK_MODEL_NAME: str = os.getenv("FALLBACK_MODEL_NAME", "yolo26n.pt")

# =============================================================================
# Video Source & Camera Zone
# =============================================================================
def _parse_camera_source(raw: str) -> Union[int, str]:
    raw_stripped = raw.strip()
    if raw_stripped.isdigit():
        return int(raw_stripped)
    return raw_stripped


# 0 = default macOS webcam; can also be an RTSP URL or path to a local video file
CAMERA_SOURCE: Union[int, str] = _parse_camera_source(os.getenv("CAMERA_SOURCE", "0"))
CAMERA_ZONE: str = os.getenv("CAMERA_ZONE", "Main Plaza - Gate North")
FRAME_WIDTH: int = int(os.getenv("FRAME_WIDTH", "1280"))
FRAME_HEIGHT: int = int(os.getenv("FRAME_HEIGHT", "720"))

# =============================================================================
# Inference & Temporal Filtering Settings
# =============================================================================
CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.45"))
PERSISTENCE_FRAMES: int = int(os.getenv("PERSISTENCE_FRAMES", "5"))
ALERT_COOLDOWN_SECONDS: int = int(os.getenv("ALERT_COOLDOWN_SECONDS", "30"))

# SAHI (Slicing Aided Hyper Inference) settings for small objects in crowded scenes
USE_SAHI: bool = os.getenv("USE_SAHI", "false").lower() in ("1", "true", "yes")
SAHI_SLICE_HEIGHT: int = int(os.getenv("SAHI_SLICE_HEIGHT", "512"))
SAHI_SLICE_WIDTH: int = int(os.getenv("SAHI_SLICE_WIDTH", "512"))
SAHI_OVERLAP_HEIGHT_RATIO: float = float(os.getenv("SAHI_OVERLAP_HEIGHT_RATIO", "0.2"))
SAHI_OVERLAP_WIDTH_RATIO: float = float(os.getenv("SAHI_OVERLAP_WIDTH_RATIO", "0.2"))

# =============================================================================
# Alert Dispatch: Dry-Run, Gmail SMTP & Telegram Configuration
# =============================================================================
# When DRY_RUN_ALERTS is True, alerts still log to SQLite, save annotated evidence
# snapshots, and print formatted email & dispatch notifications to the terminal
# without making external network calls.
DRY_RUN_ALERTS: bool = os.getenv("DRY_RUN_ALERTS", "true").lower() in ("1", "true", "yes")

# Gmail SMTP settings (use a 16-character Google App Password, never your account password)
EMAIL_ALERTS_ENABLED: bool = os.getenv("EMAIL_ALERTS_ENABLED", "true").lower() in ("1", "true", "yes")
SMTP_HOST: str = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT: int = int(os.getenv("SMTP_PORT", "465"))
SMTP_SENDER_EMAIL: str = os.getenv("SMTP_SENDER_EMAIL", "")
SMTP_APP_PASSWORD: str = os.getenv("SMTP_APP_PASSWORD", "")
SMTP_TIMEOUT_SECONDS: int = int(os.getenv("SMTP_TIMEOUT_SECONDS", "15"))

# Telegram Bot API settings (optional secondary channel)
TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "")
TELEGRAM_TIMEOUT_SECONDS: int = int(os.getenv("TELEGRAM_TIMEOUT_SECONDS", "10"))

# =============================================================================
# Multi-Department Threat Routing & Gmail Address Directory
# =============================================================================
DEPARTMENT_ROUTING: Dict[str, str] = {
    # Weapons & Armed Threats
    "gun": "Police & Armed Security",
    "rifle": "Police & Armed Security",
    "pistol": "Police & Armed Security",
    "knife": "Police & Armed Security",
    "scissors": "Police & Armed Security",
    # Thermal & Hazard Threats
    "fire": "Fire & Rescue Brigade",
    "smoke": "Fire & Rescue Brigade",
    # Medical Emergencies
    "fallen_person": "Medical & Ambulance Unit",
    # Explosive & Suspicious Object Threats
    "unattended_bag": "Bomb Squad & Control Room",
}

DEFAULT_DEPARTMENT: str = "Central Security Command"

# Replace each placeholder Gmail below (or set the corresponding environment variable)
# with the real department Gmail inbox that should receive automated security alerts.
DEPARTMENT_EMAILS: Dict[str, str] = {
    "Police & Armed Security": os.getenv("POLICE_ALERT_EMAIL", "police.security.alerts@gmail.com"),
    "Fire & Rescue Brigade": os.getenv("FIRE_ALERT_EMAIL", "fire.rescue.alerts@gmail.com"),
    "Medical & Ambulance Unit": os.getenv("MEDICAL_ALERT_EMAIL", "medical.ambulance.alerts@gmail.com"),
    "Bomb Squad & Control Room": os.getenv("BOMB_SQUAD_ALERT_EMAIL", "bombsquad.control.alerts@gmail.com"),
    "Central Security Command": os.getenv("CENTRAL_ALERT_EMAIL", "central.security.alerts@gmail.com"),
}

# BGR color palette for OpenCV tactical HUD bounding boxes per agency
DEPARTMENT_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Police & Armed Security": (45, 45, 235),     # Crimson Red
    "Fire & Rescue Brigade": (20, 115, 245),      # Signal Orange
    "Medical & Ambulance Unit": (230, 145, 30),   # Medical Blue
    "Bomb Squad & Control Room": (15, 190, 245),  # Hazard Amber
    "Central Security Command": (180, 180, 180),  # Neutral Slate
}


# =============================================================================
# Hardware & Directory Utilities
# =============================================================================
def get_compute_device() -> str:
    """
    Detect the optimal PyTorch compute device.
    Prefers Apple Silicon Metal Performance Shaders (mps), then CUDA, then CPU.
    """
    try:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_built() and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass

    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass

    return "cpu"


def resolve_model_path() -> Tuple[str, bool]:
    """
    Return (model_path_or_name, is_custom_model).
    Uses models/best.pt if present; otherwise falls back to yolo26n.pt.
    """
    if CUSTOM_MODEL_PATH.is_file():
        return str(CUSTOM_MODEL_PATH), True
    return FALLBACK_MODEL_NAME, False


def ensure_directories() -> None:
    """Ensure required local runtime directories exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
