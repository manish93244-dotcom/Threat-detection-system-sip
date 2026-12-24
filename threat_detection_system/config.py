"""
config.py
Centralized configuration for the Automated Public-Space Threat Detection & Response System.
Optimized for macOS Apple Silicon (PyTorch MPS) with automatic CUDA and CPU fallbacks.
Includes Gmail SMTP security alert routing per emergency department.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

# =============================================================================
# Filesystem Paths
# =============================================================================
BASE_DIR: Path = Path(__file__).resolve().parent
MODELS_DIR: Path = BASE_DIR / "models"
EVIDENCE_DIR: Path = BASE_DIR / "evidence_snapshots"
DB_PATH: Path = BASE_DIR / "incidents.db"


def _load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from .env if present without overriding existing env vars."""
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


_load_dotenv(BASE_DIR / ".env")

CUSTOM_MODEL_PATH: Path = MODELS_DIR / "best.pt"

# Open-Vocabulary YOLO-World v2 (detects all 9 threats + filters eyeglasses/phones out-of-the-box)
USE_OPEN_VOCAB: bool = os.getenv("USE_OPEN_VOCAB", "true").lower() in ("1", "true", "yes")
OPEN_VOCAB_MODEL_NAME: str = os.getenv("OPEN_VOCAB_MODEL_NAME", "yolov8m-worldv2.pt")
OPEN_VOCAB_BAKED_PATH: Path = MODELS_DIR / "threat_world_v2m.pt"
THREAT_YOLOE_PATH: Path = MODELS_DIR / "threat_yoloe26s.pt"
POSE_MODEL_PATH: Path = MODELS_DIR / "yolo26n-pose.pt"

# Standard YOLO fallback (upgraded from nano to medium for much higher weapon accuracy)
FALLBACK_MODEL_NAME: str = os.getenv("FALLBACK_MODEL_NAME", "yolo26m.pt")
INFERENCE_IMGSZ: int = int(os.getenv("INFERENCE_IMGSZ", "640"))

# =============================================================================
# Video Source & Camera Zone
# =============================================================================
def _parse_camera_source(raw: str) -> int | str:
    raw_stripped = raw.strip()
    if raw_stripped.isdigit():
        return int(raw_stripped)
    return raw_stripped


# 0 = default macOS webcam; can also be an RTSP URL or path to a local video file
CAMERA_SOURCE: int | str = _parse_camera_source(os.getenv("CAMERA_SOURCE", "0"))
CAMERA_ZONE: str = os.getenv("CAMERA_ZONE", "Main Plaza - Gate North")
AUTO_DETECT_LOCATION: bool = os.getenv("AUTO_DETECT_LOCATION", "true").lower() in ("1", "true", "yes")
FRAME_WIDTH: int = int(os.getenv("FRAME_WIDTH", "1280"))
FRAME_HEIGHT: int = int(os.getenv("FRAME_HEIGHT", "720"))

# =============================================================================
# Inference & Temporal Filtering Settings
# =============================================================================
CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.28"))
PERSISTENCE_FRAMES: int = int(os.getenv("PERSISTENCE_FRAMES", "5"))
ALERT_COOLDOWN_SECONDS: int = int(os.getenv("ALERT_COOLDOWN_SECONDS", "30"))

# Per-class confidence floors (strict scissors threshold prevents glasses false alarms)
CLASS_CONFIDENCE_THRESHOLDS: dict[str, float] = {
    "gun": 0.28,
    "rifle": 0.28,
    "pistol": 0.28,
    "knife": 0.28,
    "scissors": 0.65,
    "fire": 0.26,
    "smoke": 0.28,
    "fallen_person": 0.32,
    "unhealthy_person": 0.32,
    "unattended_bag": 0.40,
}

# Distractor suppression & bounding-box sanity limits
DISTRACTOR_IOU_SUPPRESSION_THRESHOLD: float = float(os.getenv("DISTRACTOR_IOU_THRESHOLD", "0.40"))
MIN_THREAT_BOX_AREA_RATIO: float = 0.0008
MAX_THREAT_BOX_AREA_RATIO: float = 0.75

# Pose-based Fall & Unhealthy / Medical-Distress Detection (yolo26n-pose.pt)
ENABLE_POSE_FALL_DETECTION: bool = os.getenv("ENABLE_POSE_FALL_DETECTION", "true").lower() in ("1", "true", "yes")
ENABLE_UNHEALTHY_PERSON_DETECTION: bool = os.getenv("ENABLE_UNHEALTHY_PERSON_DETECTION", "true").lower() in ("1", "true", "yes")
POSE_CONFIDENCE_THRESHOLD: float = float(os.getenv("POSE_CONFIDENCE_THRESHOLD", "0.30"))
FALL_TORSO_ANGLE_DEG: float = float(os.getenv("FALL_TORSO_ANGLE_DEG", "50.0"))
FALL_ASPECT_RATIO_THRESHOLD: float = float(os.getenv("FALL_ASPECT_RATIO_THRESHOLD", "1.12"))
UNHEALTHY_TORSO_SLUMP_DEG: float = float(os.getenv("UNHEALTHY_TORSO_SLUMP_DEG", "35.0"))
UNHEALTHY_PERSISTENCE_FRAMES: int = int(os.getenv("UNHEALTHY_PERSISTENCE_FRAMES", "8"))

# Flickering Flame Assist (supplements YOLO fire detection for small/webcam flames)
ENABLE_FIRE_FLICKER_DETECTION: bool = os.getenv("ENABLE_FIRE_FLICKER_DETECTION", "true").lower() in ("1", "true", "yes")

# Unattended Bag Detection (promotes stationary bags left without a nearby person)
ENABLE_UNATTENDED_BAG_DETECTION: bool = os.getenv("ENABLE_UNATTENDED_BAG_DETECTION", "true").lower() in ("1", "true", "yes")
UNATTENDED_BAG_FRAMES: int = int(os.getenv("UNATTENDED_BAG_FRAMES", "15"))

# HUD Display Filtering (show subtle grey boxes for person/objects so tracking is visible)
SHOW_NON_THREAT_BOXES: bool = os.getenv("SHOW_NON_THREAT_BOXES", "true").lower() in ("1", "true", "yes")

# One-step verification PIN required before deleting false/rumour snapshots in dashboard.py
DELETE_VERIFICATION_CODE: str = os.getenv("DELETE_VERIFICATION_CODE", "2609").strip()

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

if os.getenv("DRY_RUN_ALERTS") is None and SMTP_SENDER_EMAIL and SMTP_APP_PASSWORD:
    DRY_RUN_ALERTS = False

# Local system audible alert settings for live webcam threat confirmations
ENABLE_ALERT_SOUND: bool = os.getenv("ENABLE_ALERT_SOUND", "true").lower() in ("1", "true", "yes")
ALERT_SOUND_COOLDOWN_SECONDS: float = float(os.getenv("ALERT_SOUND_COOLDOWN_SECONDS", "3.5"))
ALERT_SOUND_PATH: Path = BASE_DIR / "assets" / "threat_alert_chime.wav"

# Telegram Bot API settings (optional secondary channel)
TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "")
TELEGRAM_TIMEOUT_SECONDS: int = int(os.getenv("TELEGRAM_TIMEOUT_SECONDS", "10"))

# =============================================================================
# Multi-Department Threat Routing & Gmail Address Directory
# =============================================================================
DEPARTMENT_ROUTING: dict[str, str] = {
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
    "unhealthy_person": "Medical & Ambulance Unit",
    # Explosive & Suspicious Object Threats
    "unattended_bag": "Bomb Squad & Control Room",
}

DEFAULT_DEPARTMENT: str = "Central Security Command"

# Map normalized raw labels/aliases to canonical monitored threat names
THREAT_LABEL_ALIASES: dict[str, str] = {
    "handgun": "pistol",
    "firearm": "gun",
    "revolver": "gun",
    "shotgun": "rifle",
    "weapon": "gun",
    "kitchen_knife": "knife",
    "sharp_blade": "knife",
    "dagger": "knife",
    "blade": "knife",
    "machete": "knife",
    "flame": "fire",
    "flames": "fire",
    "burning": "fire",
    "wildfire": "fire",
    "thick_smoke": "smoke",
    "fumes": "smoke",
    "fallen": "fallen_person",
    "person_fallen": "fallen_person",
    "person_lying_on_floor": "fallen_person",
    "collapsed_person": "fallen_person",
    "health_emergency": "fallen_person",
    "medical_emergency": "fallen_person",
    "unhealthy_person": "unhealthy_person",
    "unhealthy": "unhealthy_person",
    "sick_person": "unhealthy_person",
    "injured_person": "unhealthy_person",
    "fainting_person": "unhealthy_person",
    "person_in_distress": "unhealthy_person",
    "slumped_person": "unhealthy_person",
    "chest_pain": "unhealthy_person",
    "abandoned_bag": "unattended_bag",
    "abandoned_backpack": "unattended_bag",
    "suspicious_bag": "unattended_bag",
}

# Canonical 9 threat classes for custom training (train_threat_model.py)
THREAT_CLASSES: list[str] = [
    "gun",
    "rifle",
    "pistol",
    "knife",
    "scissors",
    "fire",
    "smoke",
    "fallen_person",
    "unhealthy_person",
    "unattended_bag",
]

# Open-vocabulary prompts mapped to canonical threat classes (used by YOLO-World v2)
PROMPT_TO_CANONICAL_THREAT: dict[str, str] = {
    "gun": "gun",
    "firearm": "gun",
    "revolver": "gun",
    "weapon": "gun",
    "rifle": "rifle",
    "shotgun": "rifle",
    "pistol": "pistol",
    "handgun": "pistol",
    "knife": "knife",
    "kitchen knife": "knife",
    "sharp blade": "knife",
    "blade": "knife",
    "dagger": "knife",
    "scissors": "scissors",
    "fire": "fire",
    "flames": "fire",
    "flame": "fire",
    "burning": "fire",
    "smoke": "smoke",
    "thick smoke": "smoke",
    "fallen person": "fallen_person",
    "person lying on floor": "fallen_person",
    "collapsed person": "fallen_person",
    "medical emergency": "fallen_person",
    "unhealthy person": "unhealthy_person",
    "sick person": "unhealthy_person",
    "injured person": "unhealthy_person",
    "person clutching chest": "unhealthy_person",
    "person fainting": "unhealthy_person",
    "unattended bag": "unattended_bag",
    "abandoned backpack": "unattended_bag",
    "suspicious bag": "unattended_bag",
}

# Hard-negative distractor classes so everyday items are NOT misclassified as weapons
OPEN_VOCAB_DISTRACTOR_CLASSES: list[str] = [
    "eyeglasses",
    "glasses",
    "sunglasses",
    "cell phone",
    "smartphone",
    "pen",
    "remote control",
    "water bottle",
    "cup",
    "wallet",
    "keys",
    "headphones",
    "ceiling fan",
    "person",
    "laptop",
]

# Primary security notification Gmail for all threat alerts (can be overridden per agency)
DEFAULT_ALERT_RECIPIENT: str = os.getenv("ALERT_RECIPIENT_EMAIL", "manish93244@gmail.com")

DEPARTMENT_EMAILS: dict[str, str] = {
    "Police & Armed Security": os.getenv("POLICE_ALERT_EMAIL", DEFAULT_ALERT_RECIPIENT),
    "Fire & Rescue Brigade": os.getenv("FIRE_ALERT_EMAIL", DEFAULT_ALERT_RECIPIENT),
    "Medical & Ambulance Unit": os.getenv("MEDICAL_ALERT_EMAIL", DEFAULT_ALERT_RECIPIENT),
    "Bomb Squad & Control Room": os.getenv("BOMB_SQUAD_ALERT_EMAIL", DEFAULT_ALERT_RECIPIENT),
    "Central Security Command": os.getenv("CENTRAL_ALERT_EMAIL", DEFAULT_ALERT_RECIPIENT),
}

# BGR color palette for OpenCV tactical HUD bounding boxes per agency
DEPARTMENT_COLORS_BGR: dict[str, tuple[int, int, int]] = {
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


def resolve_model_path() -> tuple[str, bool]:
    """
    Return (model_path_or_name, is_custom_model).
    Uses models/best.pt if present; otherwise falls back to FALLBACK_MODEL_NAME.
    """
    if CUSTOM_MODEL_PATH.is_file():
        return str(CUSTOM_MODEL_PATH), True
    return FALLBACK_MODEL_NAME, False


def ensure_directories() -> None:
    """Ensure required local runtime directories exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


_CACHED_LIVE_LOCATION: dict[str, str] | None = None


def get_live_location(force_refresh: bool = False) -> dict[str, str]:
    """
    Resolve the host's current real-world location (city, region, country, lat/lon,
    and Google Maps URL) via HTTPS/HTTP IP geolocation, cached across calls.
    Falls back cleanly to CAMERA_ZONE if offline.
    """
    global _CACHED_LIVE_LOCATION
    if _CACHED_LIVE_LOCATION is not None and not force_refresh:
        return dict(_CACHED_LIVE_LOCATION)

    fallback = {
        "label": CAMERA_ZONE,
        "coords": "",
        "lat": "",
        "lon": "",
        "maps_url": "",
        "timezone": "",
        "source": "config",
    }
    if not AUTO_DETECT_LOCATION:
        _CACHED_LIVE_LOCATION = fallback
        return dict(fallback)

    try:
        import requests

        try:
            resp = requests.get("https://ipinfo.io/json", timeout=2.5)
            if resp.ok:
                data = resp.json()
                parts = [str(data.get(k, "")).strip() for k in ("city", "region", "country")]
                label = ", ".join(p for p in parts if p)
                loc_str = str(data.get("loc", "")).strip()
                lat, lon = ("", "")
                if "," in loc_str:
                    lat, lon = [x.strip() for x in loc_str.split(",", 1)]
                if label or (lat and lon):
                    info = {
                        "label": label or CAMERA_ZONE,
                        "coords": f"{lat}, {lon}" if lat and lon else "",
                        "lat": lat,
                        "lon": lon,
                        "maps_url": f"https://maps.google.com/?q={lat},{lon}" if lat and lon else "",
                        "timezone": str(data.get("timezone", "")).strip(),
                        "source": "ipinfo",
                    }
                    _CACHED_LIVE_LOCATION = info
                    return dict(info)
        except Exception:
            pass

        try:
            resp = requests.get(
                "http://ip-api.com/json/?fields=status,city,regionName,countryCode,lat,lon,timezone",
                timeout=2.5,
            )
            if resp.ok:
                data = resp.json()
                if data.get("status") == "success":
                    parts = [str(data.get(k, "")).strip() for k in ("city", "regionName", "countryCode")]
                    label = ", ".join(p for p in parts if p)
                    lat = str(data.get("lat", "")).strip()
                    lon = str(data.get("lon", "")).strip()
                    info = {
                        "label": label or CAMERA_ZONE,
                        "coords": f"{lat}, {lon}" if lat and lon else "",
                        "lat": lat,
                        "lon": lon,
                        "maps_url": f"https://maps.google.com/?q={lat},{lon}" if lat and lon else "",
                        "timezone": str(data.get("timezone", "")).strip(),
                        "source": "ip-api",
                    }
                    _CACHED_LIVE_LOCATION = info
                    return dict(info)
        except Exception:
            pass
    except Exception:
        pass

    _CACHED_LIVE_LOCATION = fallback
    return dict(fallback)


def get_default_camera_zone() -> str:
    """
    Return the effective camera location label: respects explicit CAMERA_ZONE env
    overrides, otherwise uses the live auto-detected location.
    """
    raw_env = os.getenv("CAMERA_ZONE", "").strip()
    if raw_env and raw_env.upper() != "AUTO" and raw_env != "Main Plaza - Gate North":
        return raw_env
    if AUTO_DETECT_LOCATION:
        loc = get_live_location()
        if loc.get("label"):
            return loc["label"]
    return CAMERA_ZONE
