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

CUSTOM_MODEL_PATH: Path = MODELS_DIR / "best.pt"
<<<<<<< HEAD
THREAT_MODEL_PATH: Path = MODELS_DIR / "threat_yoloe26s.pt"
POSE_MODEL_PATH: Path = MODELS_DIR / "yolo26n-pose.pt"
FALLBACK_MODEL_NAME: str = os.getenv("FALLBACK_MODEL_NAME", "yolo26n.pt")
=======

# Open-Vocabulary YOLO-World v2 (detects all 9 threats + filters eyeglasses/phones out-of-the-box)
USE_OPEN_VOCAB: bool = os.getenv("USE_OPEN_VOCAB", "true").lower() in ("1", "true", "yes")
OPEN_VOCAB_MODEL_NAME: str = os.getenv("OPEN_VOCAB_MODEL_NAME", "yolov8m-worldv2.pt")

# Standard YOLO fallback (upgraded from nano to medium for much higher weapon accuracy)
FALLBACK_MODEL_NAME: str = os.getenv("FALLBACK_MODEL_NAME", "yolo26m.pt")
INFERENCE_IMGSZ: int = int(os.getenv("INFERENCE_IMGSZ", "640"))
>>>>>>> acd2b61626d14896774dfbadc804e2b406cdc7a9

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
FRAME_WIDTH: int = int(os.getenv("FRAME_WIDTH", "1280"))
FRAME_HEIGHT: int = int(os.getenv("FRAME_HEIGHT", "720"))

# =============================================================================
# Inference & Temporal Filtering Settings
# =============================================================================
<<<<<<< HEAD
CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
PERSISTENCE_FRAMES: int = int(os.getenv("PERSISTENCE_FRAMES", "5"))
ALERT_COOLDOWN_SECONDS: int = int(os.getenv("ALERT_COOLDOWN_SECONDS", "30"))

# Pose-based Fall / Health Emergency Detection (yolo26n-pose.pt)
ENABLE_POSE_FALL_DETECTION: bool = os.getenv("ENABLE_POSE_FALL_DETECTION", "true").lower() in ("1", "true", "yes")
POSE_CONFIDENCE_THRESHOLD: float = float(os.getenv("POSE_CONFIDENCE_THRESHOLD", "0.40"))
FALL_TORSO_ANGLE_DEG: float = float(os.getenv("FALL_TORSO_ANGLE_DEG", "52.0"))
FALL_ASPECT_RATIO_THRESHOLD: float = float(os.getenv("FALL_ASPECT_RATIO_THRESHOLD", "1.15"))

# Unattended Bag Detection (promotes stationary bags left without a nearby person)
ENABLE_UNATTENDED_BAG_DETECTION: bool = os.getenv("ENABLE_UNATTENDED_BAG_DETECTION", "true").lower() in ("1", "true", "yes")
UNATTENDED_BAG_FRAMES: int = int(os.getenv("UNATTENDED_BAG_FRAMES", "15"))

# HUD Display Filtering (show subtle grey boxes for person/objects so tracking is visible)
SHOW_NON_THREAT_BOXES: bool = os.getenv("SHOW_NON_THREAT_BOXES", "true").lower() in ("1", "true", "yes")
=======
CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.50"))
PERSISTENCE_FRAMES: int = int(os.getenv("PERSISTENCE_FRAMES", "5"))
ALERT_COOLDOWN_SECONDS: int = int(os.getenv("ALERT_COOLDOWN_SECONDS", "30"))

# Stricter per-class confidence thresholds to reduce false positives (e.g. glasses -> scissors)
CLASS_CONFIDENCE_THRESHOLDS: dict[str, float] = {
    "gun": 0.50,
    "rifle": 0.50,
    "pistol": 0.50,
    "knife": 0.48,
    "scissors": 0.68,
    "fire": 0.50,
    "smoke": 0.52,
    "fallen_person": 0.55,
    "unattended_bag": 0.55,
}

# Distractor suppression & bounding-box sanity limits
DISTRACTOR_IOU_SUPPRESSION_THRESHOLD: float = float(os.getenv("DISTRACTOR_IOU_THRESHOLD", "0.40"))
MIN_THREAT_BOX_AREA_RATIO: float = 0.0008
MAX_THREAT_BOX_AREA_RATIO: float = 0.75
>>>>>>> acd2b61626d14896774dfbadc804e2b406cdc7a9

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
    # Explosive & Suspicious Object Threats
    "unattended_bag": "Bomb Squad & Control Room",
}

DEFAULT_DEPARTMENT: str = "Central Security Command"

<<<<<<< HEAD
# Map open-vocabulary / synonym labels to canonical monitored threat names
THREAT_LABEL_ALIASES: Dict[str, str] = {
    "handgun": "gun",
    "firearm": "gun",
    "revolver": "gun",
    "shotgun": "gun",
    "weapon": "gun",
    "kitchen_knife": "knife",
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
    "abandoned_bag": "unattended_bag",
    "suspicious_bag": "unattended_bag",
=======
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
    "unattended_bag",
]

# Open-vocabulary prompts mapped to canonical threat classes (used by YOLO-World v2)
PROMPT_TO_CANONICAL_THREAT: dict[str, str] = {
    "gun": "gun",
    "firearm": "gun",
    "rifle": "rifle",
    "pistol": "pistol",
    "handgun": "pistol",
    "knife": "knife",
    "kitchen knife": "knife",
    "sharp blade": "knife",
    "scissors": "scissors",
    "fire": "fire",
    "flames": "fire",
    "smoke": "smoke",
    "fallen person": "fallen_person",
    "person lying on floor": "fallen_person",
    "unattended bag": "unattended_bag",
    "abandoned backpack": "unattended_bag",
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

# Replace each placeholder Gmail below (or set the corresponding environment variable)
# with the real department Gmail inbox that should receive automated security alerts.
DEPARTMENT_EMAILS: dict[str, str] = {
    "Police & Armed Security": os.getenv("POLICE_ALERT_EMAIL", "police.security.alerts@gmail.com"),
    "Fire & Rescue Brigade": os.getenv("FIRE_ALERT_EMAIL", "fire.rescue.alerts@gmail.com"),
    "Medical & Ambulance Unit": os.getenv("MEDICAL_ALERT_EMAIL", "medical.ambulance.alerts@gmail.com"),
    "Bomb Squad & Control Room": os.getenv("BOMB_SQUAD_ALERT_EMAIL", "bombsquad.control.alerts@gmail.com"),
    "Central Security Command": os.getenv("CENTRAL_ALERT_EMAIL", "central.security.alerts@gmail.com"),
>>>>>>> acd2b61626d14896774dfbadc804e2b406cdc7a9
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
    Priority:
      1. models/best.pt (user-trained custom weights)
      2. models/threat_yoloe26s.pt (preconfigured open-vocab threat detector)
      3. FALLBACK_MODEL_NAME (default yolo26n.pt)
    """
    if CUSTOM_MODEL_PATH.is_file():
        return str(CUSTOM_MODEL_PATH), True
    if THREAT_MODEL_PATH.is_file():
        return str(THREAT_MODEL_PATH), True
    return FALLBACK_MODEL_NAME, False


def ensure_directories() -> None:
    """Ensure required local runtime directories exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
