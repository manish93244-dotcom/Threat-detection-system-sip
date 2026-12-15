"""
detector_engine.py
Real-time OpenCV + Ultralytics YOLO / SAHI threat detection engine.
Supports Apple Silicon MPS acceleration, temporal persistence filtering,
per-class cooldown timers, tactical HUD rendering, and batch video analysis.
"""

from __future__ import annotations

import argparse
import logging
import math
import platform
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
<<<<<<< HEAD
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union
=======
>>>>>>> acd2b61626d14896774dfbadc804e2b406cdc7a9

import cv2
import numpy as np
from ultralytics import YOLO

try:
    from ultralytics import YOLOWorld
except ImportError:
    YOLOWorld = None  # type: ignore[assignment]

import config
from alert_dispatcher import (
    AlertDispatcher,
    IncidentRecord,
    is_monitored_threat,
    normalize_threat_label,
    resolve_department,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("detector_engine")


@dataclass(frozen=True)
class Detection:
    """Normalized bounding box prediction."""

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    department: str
    is_threat: bool


def compute_iou(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> float:
    """Compute Intersection-over-Union (IoU) between two xyxy bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union_area = area_a + area_b - inter_area
    return float(inter_area / union_area) if union_area > 0 else 0.0


def map_raw_label(raw_label: str) -> tuple[str, bool]:
    """
    Map a raw model class label (custom YOLO, COCO, or YOLO-World prompt)
    into (canonical_label, is_monitored_threat).
    """
    cleaned = raw_label.strip().lower()
    if cleaned in config.PROMPT_TO_CANONICAL_THREAT:
        canonical = config.PROMPT_TO_CANONICAL_THREAT[cleaned]
        return canonical, is_monitored_threat(canonical)

    normalized = normalize_threat_label(cleaned)
    if normalized in config.PROMPT_TO_CANONICAL_THREAT:
        canonical = config.PROMPT_TO_CANONICAL_THREAT[normalized]
        return canonical, is_monitored_threat(canonical)

    return normalized, is_monitored_threat(normalized)


class TemporalPersistenceFilter:
    """
    Requires a threat class to appear in N consecutive frames before firing.
    Prevents single-frame false positives from triggering emergency dispatch.
    """

    def __init__(self, required_frames: int = config.PERSISTENCE_FRAMES) -> None:
        self.required_frames = max(1, int(required_frames))
        self._streaks: dict[str, int] = {}

    def update(self, detected_threats: dict[str, float]) -> dict[str, int]:
        """
        Update consecutive frame counts for all tracked threat classes.
        Returns the current streak dictionary.
        """
        present = set(detected_threats.keys())
        for label in list(self._streaks.keys()):
            if label not in present:
                self._streaks[label] = 0

        for label in present:
            self._streaks[label] = self._streaks.get(label, 0) + 1

        return dict(self._streaks)

    def get_streak(self, label: str) -> int:
        return self._streaks.get(label, 0)

    def is_confirmed(self, label: str) -> bool:
        return self._streaks.get(label, 0) >= self.required_frames

    def reset(self) -> None:
        self._streaks.clear()


class PerClassCooldownTimer:
    """Prevents duplicate alert spam by enforcing a cooldown per threat class."""

    def __init__(self, cooldown_seconds: float = config.ALERT_COOLDOWN_SECONDS) -> None:
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._last_alert_time: dict[str, float] = {}

    def can_alert(self, label: str, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        last_time = self._last_alert_time.get(label)
        if last_time is None:
            return True
        return (current - last_time) >= self.cooldown_seconds

    def record_alert(self, label: str, now: float | None = None) -> None:
        self._last_alert_time[label] = time.monotonic() if now is None else now

    def remaining_seconds(self, label: str, now: float | None = None) -> float:
        current = time.monotonic() if now is None else now
        last_time = self._last_alert_time.get(label)
        if last_time is None:
            return 0.0
        return max(0.0, self.cooldown_seconds - (current - last_time))

    def reset(self) -> None:
        self._last_alert_time.clear()


def _bbox_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter_area / float(area_a + area_b - inter_area)


def _bbox_proximity(
    bag_box: Tuple[int, int, int, int],
    person_box: Tuple[int, int, int, int],
    margin_ratio: float = 0.40,
) -> bool:
    """Return True if a person bounding box is near or overlapping a bag bounding box."""
    bx1, by1, bx2, by2 = bag_box
    bw = max(1, bx2 - bx1)
    bh = max(1, by2 - by1)
    pad_x = int(round(bw * margin_ratio))
    pad_y = int(round(bh * margin_ratio))
    expanded = (bx1 - pad_x, by1 - pad_y, bx2 + pad_x, by2 + pad_y)
    px1, py1, px2, py2 = person_box
    return not (px2 < expanded[0] or px1 > expanded[2] or py2 < expanded[1] or py1 > expanded[3])


def _mean_visible_point(
    keypoints_xy: Sequence[Sequence[float]],
    keypoints_conf: Sequence[float],
    indices: Sequence[int],
    min_conf: float = 0.25,
) -> Optional[Tuple[float, float]]:
    """Average (x, y) over keypoint indices meeting the visibility threshold."""
    pts = [
        (float(keypoints_xy[idx][0]), float(keypoints_xy[idx][1]))
        for idx in indices
        if idx < len(keypoints_xy) and idx < len(keypoints_conf) and float(keypoints_conf[idx]) >= min_conf
    ]
    if not pts:
        return None
    return (
        sum(p[0] for p in pts) / len(pts),
        sum(p[1] for p in pts) / len(pts),
    )


def is_person_fallen(
    bbox: Tuple[int, int, int, int],
    keypoints_xy: Sequence[Sequence[float]],
    keypoints_conf: Sequence[float],
    torso_angle_threshold: float = config.FALL_TORSO_ANGLE_DEG,
    aspect_threshold: float = config.FALL_ASPECT_RATIO_THRESHOLD,
) -> Tuple[bool, float]:
    """
    Evaluate COCO-17 pose keypoints and bounding box geometry to detect a fallen person.
    Guards against false alarms from close-up seated/webcam upper-body framing by
    requiring visible lower-body landmarks (hips, knees, or ankles).
    """
    x1, y1, x2, y2 = bbox
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    aspect = w / float(h)

    head_pt = _mean_visible_point(keypoints_xy, keypoints_conf, (0, 1, 2, 3, 4))
    shoulder_pt = _mean_visible_point(keypoints_xy, keypoints_conf, (5, 6))
    hip_pt = _mean_visible_point(keypoints_xy, keypoints_conf, (11, 12))
    leg_pt = _mean_visible_point(keypoints_xy, keypoints_conf, (13, 14, 15, 16))

    # Require lower-body evidence so close-up head/shoulder shots are never misread as falls
    if hip_pt is None and leg_pt is None:
        return False, 0.0

    torso_angle_deg: Optional[float] = None
    if shoulder_pt is not None and hip_pt is not None:
        dx = abs(shoulder_pt[0] - hip_pt[0])
        dy = abs(shoulder_pt[1] - hip_pt[1])
        torso_angle_deg = math.degrees(math.atan2(dx, max(1e-3, dy)))

    body_anchor_top = head_pt or shoulder_pt
    body_anchor_bot = leg_pt or hip_pt
    full_body_angle_deg: Optional[float] = None
    if body_anchor_top is not None and body_anchor_bot is not None:
        dx = abs(body_anchor_top[0] - body_anchor_bot[0])
        dy = abs(body_anchor_top[1] - body_anchor_bot[1])
        full_body_angle_deg = math.degrees(math.atan2(dx, max(1e-3, dy)))

    if torso_angle_deg is not None and torso_angle_deg >= torso_angle_threshold:
        if aspect >= 0.95 or (full_body_angle_deg is not None and full_body_angle_deg >= torso_angle_threshold * 0.9):
            score = min(0.95, 0.65 + (torso_angle_deg - torso_angle_threshold) / 100.0)
            return True, round(score, 3)

    if full_body_angle_deg is not None and full_body_angle_deg >= torso_angle_threshold and aspect >= aspect_threshold:
        score = min(0.92, 0.62 + (full_body_angle_deg - torso_angle_threshold) / 100.0)
        return True, round(score, 3)

    if aspect >= max(1.35, aspect_threshold) and body_anchor_top is not None and hip_pt is not None:
        # Head/shoulders nearly level with or below hips while horizontally elongated
        if body_anchor_top[1] >= hip_pt[1] - 0.25 * h:
            return True, min(0.88, 0.60 + (aspect - 1.35) * 0.15)

    return False, 0.0


class UnattendedBagTracker:
    """Tracks bags across frames and flags ones left without a nearby person."""

    BAG_LABELS = {"backpack", "suitcase", "handbag"}

    def __init__(self, required_frames: int = config.UNATTENDED_BAG_FRAMES) -> None:
        self.required_frames = max(1, int(required_frames))
        self._tracks: List[Dict[str, object]] = []

    def update(
        self,
        bag_detections: List[Detection],
        person_boxes: List[Tuple[int, int, int, int]],
    ) -> List[Detection]:
        matched_indices = set()
        promoted: List[Detection] = []

        for bag in bag_detections:
            best_idx = -1
            best_iou = 0.25
            for idx, track in enumerate(self._tracks):
                if idx in matched_indices:
                    continue
                iou = _bbox_iou(bag.bbox, track["bbox"])  # type: ignore[arg-type]
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            has_person_nearby = any(_bbox_proximity(bag.bbox, pbox) for pbox in person_boxes)
            if best_idx >= 0:
                matched_indices.add(best_idx)
                track = self._tracks[best_idx]
                track["bbox"] = bag.bbox
                track["missed"] = 0
                track["streak"] = 0 if has_person_nearby else int(track["streak"]) + 1  # type: ignore[arg-type]
            else:
                track = {
                    "bbox": bag.bbox,
                    "missed": 0,
                    "streak": 0 if has_person_nearby else 1,
                }
                self._tracks.append(track)
                matched_indices.add(len(self._tracks) - 1)

            if int(track["streak"]) >= self.required_frames:  # type: ignore[arg-type]
                promoted.append(
                    Detection(
                        label="unattended_bag",
                        confidence=bag.confidence,
                        bbox=bag.bbox,
                        department=resolve_department("unattended_bag"),
                        is_threat=True,
                    )
                )

        surviving: List[Dict[str, object]] = []
        for idx, track in enumerate(self._tracks):
            if idx not in matched_indices:
                track["missed"] = int(track["missed"]) + 1  # type: ignore[arg-type]
            if int(track["missed"]) <= 3:  # type: ignore[arg-type]
                surviving.append(track)
        self._tracks = surviving
        return promoted

    def reset(self) -> None:
        self._tracks.clear()


class ThreatDetectorEngine:
    """
    Modular real-time threat detection engine combining Ultralytics YOLO,
    optional SAHI sliced inference, temporal persistence, cooldown management,
    tactical HUD overlays, and automated multi-department dispatch.
    """

    def __init__(
        self,
        camera_zone: str = config.CAMERA_ZONE,
        confidence_threshold: float = config.CONFIDENCE_THRESHOLD,
        persistence_frames: int = config.PERSISTENCE_FRAMES,
        cooldown_seconds: float = config.ALERT_COOLDOWN_SECONDS,
        use_sahi: bool = config.USE_SAHI,
        use_open_vocab: bool = config.USE_OPEN_VOCAB,
        imgsz: int = config.INFERENCE_IMGSZ,
        dry_run_alerts: bool = config.DRY_RUN_ALERTS,
<<<<<<< HEAD
        model_path_override: Optional[str] = None,
        dispatcher: Optional[AlertDispatcher] = None,
        enable_pose_fall: bool = config.ENABLE_POSE_FALL_DETECTION,
        enable_unattended_bag: bool = config.ENABLE_UNATTENDED_BAG_DETECTION,
        show_non_threat_boxes: bool = config.SHOW_NON_THREAT_BOXES,
=======
        model_path_override: str | None = None,
        dispatcher: AlertDispatcher | None = None,
>>>>>>> acd2b61626d14896774dfbadc804e2b406cdc7a9
    ) -> None:
        config.ensure_directories()

        self.camera_zone = camera_zone
        self.confidence_threshold = float(confidence_threshold)
        self.use_sahi = bool(use_sahi)
<<<<<<< HEAD
        self.enable_pose_fall = bool(enable_pose_fall)
        self.enable_unattended_bag = bool(enable_unattended_bag)
        self.show_non_threat_boxes = bool(show_non_threat_boxes)
=======
        self.use_open_vocab = bool(use_open_vocab)
        self.imgsz = max(320, int(imgsz))
>>>>>>> acd2b61626d14896774dfbadc804e2b406cdc7a9
        self.device = config.get_compute_device()
        self.dispatcher = dispatcher or AlertDispatcher(dry_run=dry_run_alerts)
        self.persistence = TemporalPersistenceFilter(required_frames=persistence_frames)
        self.cooldown = PerClassCooldownTimer(cooldown_seconds=cooldown_seconds)
        self.bag_tracker = UnattendedBagTracker(required_frames=config.UNATTENDED_BAG_FRAMES)

        if model_path_override:
            self.model_path = model_path_override
            self.is_custom_model = Path(model_path_override).is_file()
        else:
            self.model_path, self.is_custom_model = config.resolve_model_path()

<<<<<<< HEAD
        self.yolo_model: Optional[YOLO] = None
        self.pose_model: Optional[YOLO] = None
=======
        self.yolo_model: YOLO | None = None
>>>>>>> acd2b61626d14896774dfbadc804e2b406cdc7a9
        self.sahi_model = None
        self.is_open_vocab_active: bool = False
        self._active_banner_text: str = ""
        self._active_banner_color: tuple[int, int, int] = (45, 45, 235)
        self._banner_expiry: float = 0.0

        self._load_models()

    def _load_models(self) -> None:
<<<<<<< HEAD
        """Load primary threat YOLO model, optional pose fall detector, and SAHI wrapper."""
        source_kind = "threat model" if self.is_custom_model else "fallback pretrained model"
        logger.info("Loading %s '%s' on device '%s'...", source_kind, self.model_path, self.device)
        try:
=======
        """
        3-tier model loading priority:
        1. Custom fine-tuned weights at models/best.pt (highest accuracy)
        2. Open-vocabulary YOLO-World v2 with all 9 threats + hard-negative distractors
        3. Upgraded medium YOLO fallback (yolo26m.pt / yolo11m.pt)
        """
        if self.is_custom_model:
            logger.info("Loading custom trained model '%s' on device '%s'...", self.model_path, self.device)
>>>>>>> acd2b61626d14896774dfbadc804e2b406cdc7a9
            self.yolo_model = YOLO(self.model_path)
            self.is_open_vocab_active = False
        elif self.use_open_vocab and YOLOWorld is not None:
            try:
                vocab_classes = list(config.PROMPT_TO_CANONICAL_THREAT.keys()) + list(
                    config.OPEN_VOCAB_DISTRACTOR_CLASSES
                )
                logger.info(
                    "Loading open-vocabulary YOLO-World '%s' with %d threat + distractor prompts on '%s'...",
                    config.OPEN_VOCAB_MODEL_NAME,
                    len(vocab_classes),
                    self.device,
                )
                world_model = YOLOWorld(config.OPEN_VOCAB_MODEL_NAME)
                world_model.set_classes(vocab_classes)
                self.yolo_model = world_model
                self.model_path = config.OPEN_VOCAB_MODEL_NAME
                self.is_open_vocab_active = True
            except Exception as exc:
                logger.warning(
                    "Open-vocabulary YOLO-World unavailable (%s). "
                    "Tip: run 'pip install git+https://github.com/ultralytics/CLIP.git' to enable "
                    "zero-shot gun/fire/smoke/eyeglasses filtering. Falling back to '%s'.",
                    exc,
                    self.model_path,
                )
                self._load_standard_fallback()
        else:
            self._load_standard_fallback()

        if self.enable_pose_fall:
            pose_source = str(config.POSE_MODEL_PATH) if config.POSE_MODEL_PATH.is_file() else "yolo26n-pose.pt"
            try:
                logger.info("Loading pose fall-detection model '%s'...", pose_source)
                self.pose_model = YOLO(pose_source)
            except Exception as exc:
                logger.warning(
                    "Could not load pose fall detector '%s' (%s). Continuing without pose fall analysis.",
                    pose_source,
                    exc,
                )
                self.pose_model = None

        if self.use_sahi:
            self._init_sahi_model()

    def _load_standard_fallback(self) -> None:
        """Load the standard fallback YOLO weights with safe secondary fallbacks."""
        candidates = [self.model_path]
        for alt in ("yolo11m.pt", "yolo26n.pt"):
            if alt not in candidates:
                candidates.append(alt)

        last_exc: Exception | None = None
        for candidate in candidates:
            try:
                logger.info("Loading fallback YOLO model '%s' on device '%s'...", candidate, self.device)
                self.yolo_model = YOLO(candidate)
                self.model_path = candidate
                self.is_open_vocab_active = False
                return
            except Exception as exc:
                last_exc = exc
                logger.warning("Could not load '%s' (%s); trying next fallback...", candidate, exc)

        raise RuntimeError(
            f"Failed to load any YOLO model ({candidates}). "
            f"Ensure weights exist locally or an internet connection is available. Original error: {last_exc}"
        ) from last_exc

    def _init_sahi_model(self) -> None:
        """Initialize the SAHI AutoDetectionModel wrapper for sliced inference."""
        if self.sahi_model is not None:
            return
        try:
            from sahi import AutoDetectionModel

            logger.info("Initializing SAHI sliced inference model on '%s'...", self.device)
            self.sahi_model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=self.model_path,
                confidence_threshold=self.confidence_threshold,
                device=self.device,
            )
        except Exception as exc:
            logger.warning(
                "Could not initialize SAHI on '%s' (%s). Falling back to standard YOLO inference.",
                self.device,
                exc,
            )
            self.use_sahi = False
            self.sahi_model = None

    def set_sahi_enabled(self, enabled: bool) -> bool:
        """Toggle SAHI sliced inference safely at runtime."""
        if enabled:
            self.use_sahi = True
            self._init_sahi_model()
        else:
            self.use_sahi = False
        return self.use_sahi

<<<<<<< HEAD
    def _predict_with_mps_fallback(self, model: YOLO, frame: np.ndarray, conf: float):
        """Run Ultralytics prediction on configured device, falling back to CPU on MPS errors."""
=======
    def _filter_false_positives(
        self,
        raw_detections: list[Detection],
        frame_shape: tuple[int, ...],
    ) -> list[Detection]:
        """
        Reduce false alarms by:
        1. Enforcing per-class minimum confidence thresholds (e.g. stricter scissors threshold).
        2. Filtering implausibly tiny or full-frame boxes.
        3. Suppressing threats overlapped by hard-negative distractors (e.g. eyeglasses, phones).
        4. Resolving overlapping knife vs. scissors ambiguity on the same object.
        """
        frame_h, frame_w = frame_shape[:2]
        frame_area = max(1, frame_h * frame_w)
        distractor_set = {
            normalize_threat_label(lbl) for lbl in config.OPEN_VOCAB_DISTRACTOR_CLASSES
        }

        non_threats = [d for d in raw_detections if not d.is_threat]
        distractors = [d for d in non_threats if d.label in distractor_set and d.label != "person"]
        candidate_threats: list[Detection] = []

        for det in raw_detections:
            if not det.is_threat:
                continue

            min_conf = max(
                self.confidence_threshold,
                config.CLASS_CONFIDENCE_THRESHOLDS.get(det.label, self.confidence_threshold),
            )
            if det.confidence < min_conf:
                continue

            x1, y1, x2, y2 = det.bbox
            box_area = max(0, x2 - x1) * max(0, y2 - y1)
            area_ratio = box_area / frame_area
            if area_ratio < config.MIN_THREAT_BOX_AREA_RATIO or area_ratio > config.MAX_THREAT_BOX_AREA_RATIO:
                continue

            # Suppress if an overlapping everyday distractor (e.g. eyeglasses) explains the box
            suppressed = False
            for dist in distractors:
                iou = compute_iou(det.bbox, dist.bbox)
                if iou >= config.DISTRACTOR_IOU_SUPPRESSION_THRESHOLD and dist.confidence >= det.confidence * 0.70:
                    suppressed = True
                    break
            if not suppressed:
                candidate_threats.append(det)

        # Cross-class disambiguation for overlapping weapon detections (e.g. knife vs scissors)
        final_threats: list[Detection] = []
        sorted_threats = sorted(candidate_threats, key=lambda d: d.confidence, reverse=True)
        for det in sorted_threats:
            conflict = False
            for kept_idx, kept in enumerate(final_threats):
                if compute_iou(det.bbox, kept.bbox) >= 0.50:
                    # Prefer knife over scissors if their confidences are very close
                    if det.label == "knife" and kept.label == "scissors" and det.confidence >= kept.confidence - 0.08:
                        final_threats[kept_idx] = det
                    conflict = True
                    break
            if not conflict:
                final_threats.append(det)

        return final_threats + non_threats

    def _predict_standard_yolo(self, frame: np.ndarray) -> list[Detection]:
        assert self.yolo_model is not None
        # Query slightly below base threshold so distractors can participate in IoU suppression
        query_conf = max(0.20, min(self.confidence_threshold, 0.35))
>>>>>>> acd2b61626d14896774dfbadc804e2b406cdc7a9
        try:
            return model.predict(
                source=frame,
<<<<<<< HEAD
                conf=conf,
=======
                conf=query_conf,
                imgsz=self.imgsz,
>>>>>>> acd2b61626d14896774dfbadc804e2b406cdc7a9
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            if self.device == "mps":
                logger.warning("MPS inference error (%s); retrying on CPU.", exc)
                self.device = "cpu"
                return model.predict(
                    source=frame,
<<<<<<< HEAD
                    conf=conf,
=======
                    conf=query_conf,
                    imgsz=self.imgsz,
>>>>>>> acd2b61626d14896774dfbadc804e2b406cdc7a9
                    device="cpu",
                    verbose=False,
                )
            raise

    def _predict_standard_yolo(self, frame: np.ndarray) -> List[Detection]:
        assert self.yolo_model is not None
        results = self._predict_with_mps_fallback(self.yolo_model, frame, self.confidence_threshold)

        raw_detections: list[Detection] = []
        if not results:
            return raw_detections

        result = results[0]
        names = result.names or {}
        if result.boxes is None:
            return raw_detections

        for box in result.boxes:
            cls_idx = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            raw_label = str(names.get(cls_idx, f"class_{cls_idx}"))
            canonical_label, threat = map_raw_label(raw_label)
            if not threat and conf < self.confidence_threshold and canonical_label not in {
                normalize_threat_label(lbl) for lbl in config.OPEN_VOCAB_DISTRACTOR_CLASSES
            }:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            dept = resolve_department(canonical_label) if threat else config.DEFAULT_DEPARTMENT
            raw_detections.append(
                Detection(
                    label=canonical_label,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    department=dept,
                    is_threat=threat,
                )
            )
        return self._filter_false_positives(raw_detections, frame.shape)

    def _predict_sahi(self, frame: np.ndarray) -> list[Detection]:
        if self.sahi_model is None:
            self._init_sahi_model()
        if self.sahi_model is None:
            return self._predict_standard_yolo(frame)

        from sahi.predict import get_sliced_prediction

        # SAHI expects RGB numpy arrays
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        sahi_result = get_sliced_prediction(
            image=rgb_frame,
            detection_model=self.sahi_model,
            slice_height=config.SAHI_SLICE_HEIGHT,
            slice_width=config.SAHI_SLICE_WIDTH,
            overlap_height_ratio=config.SAHI_OVERLAP_HEIGHT_RATIO,
            overlap_width_ratio=config.SAHI_OVERLAP_WIDTH_RATIO,
            verbose=0,
        )

        raw_detections: list[Detection] = []
        for obj in sahi_result.object_prediction_list:
            conf = float(obj.score.value)
            if conf < max(0.25, self.confidence_threshold - 0.15):
                continue
            canonical_label, threat = map_raw_label(str(obj.category.name))
            x1, y1, x2, y2 = [int(round(v)) for v in obj.bbox.to_xyxy()]
            dept = resolve_department(canonical_label) if threat else config.DEFAULT_DEPARTMENT
            raw_detections.append(
                Detection(
                    label=canonical_label,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    department=dept,
                    is_threat=threat,
                )
            )
        return self._filter_false_positives(raw_detections, frame.shape)

<<<<<<< HEAD
    def _predict_pose_falls(
        self, frame: np.ndarray
    ) -> Tuple[List[Detection], List[Tuple[int, int, int, int]]]:
        """
        Run pose estimation to detect fallen people (health emergencies) and
        collect person bounding boxes for unattended-bag proximity checks.
        """
        if self.pose_model is None or not self.enable_pose_fall:
            return [], []

        results = self._predict_with_mps_fallback(
            self.pose_model, frame, config.POSE_CONFIDENCE_THRESHOLD
        )
        if not results:
            return [], []

        result = results[0]
        if result.boxes is None:
            return [], []

        kpts_xy = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else None
        kpts_conf = (
            result.keypoints.conf.cpu().numpy()
            if result.keypoints is not None and result.keypoints.conf is not None
            else None
        )

        fall_detections: List[Detection] = []
        person_boxes: List[Tuple[int, int, int, int]] = []
        for idx, box in enumerate(result.boxes):
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            bbox = (x1, y1, x2, y2)
            person_boxes.append(bbox)

            if kpts_xy is None or kpts_conf is None or idx >= len(kpts_xy):
                continue

            fallen, fall_conf = is_person_fallen(bbox, kpts_xy[idx], kpts_conf[idx])
            if fallen:
                det_conf = min(0.98, max(fall_conf, float(box.conf[0].item()) * fall_conf))
                fall_detections.append(
                    Detection(
                        label="fallen_person",
                        confidence=det_conf,
                        bbox=bbox,
                        department=resolve_department("fallen_person"),
                        is_threat=True,
                    )
                )

        return fall_detections, person_boxes

    @staticmethod
    def _deduplicate_detections(detections: List[Detection], iou_threshold: float = 0.45) -> List[Detection]:
        """Suppress duplicate overlapping detections of the same label, keeping highest confidence."""
        ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
        kept: List[Detection] = []
        for candidate in ordered:
            if any(
                existing.label == candidate.label and _bbox_iou(existing.bbox, candidate.bbox) >= iou_threshold
                for existing in kept
            ):
                continue
            kept.append(candidate)
        return kept

    def detect_frame(self, frame: np.ndarray) -> List[Detection]:
        """Run threat detection (YOLO/SAHI) + pose fall detection + unattended-bag check."""
        primary = self._predict_sahi(frame) if self.use_sahi else self._predict_standard_yolo(frame)
        fall_detections, pose_persons = self._predict_pose_falls(frame)

        combined = primary + fall_detections
        if self.enable_unattended_bag:
            bag_detections = [
                d for d in primary if d.label in UnattendedBagTracker.BAG_LABELS
            ]
            person_boxes = pose_persons + [d.bbox for d in primary if d.label == "person"]
            combined.extend(self.bag_tracker.update(bag_detections, person_boxes))

        return self._deduplicate_detections(combined)
=======
    def detect_frame(self, frame: np.ndarray) -> list[Detection]:
        """Run either SAHI sliced inference or standard/open-vocab YOLO inference on one BGR frame."""
        if self.use_sahi and not self.is_open_vocab_active:
            return self._predict_sahi(frame)
        return self._predict_standard_yolo(frame)
>>>>>>> acd2b61626d14896774dfbadc804e2b406cdc7a9

    def draw_tactical_hud(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        fps: float,
        now_monotonic: float | None = None,
    ) -> np.ndarray:
        """Render clean tactical bounding boxes, telemetry header, and alert status banner."""
        annotated = frame.copy()
        height, width = annotated.shape[:2]
        now = time.monotonic() if now_monotonic is None else now_monotonic

        # 1. Draw bounding boxes for monitored threats (and optional non-threats)
        for det in detections:
            if not det.is_threat and not self.show_non_threat_boxes:
                continue

            x1, y1, x2, y2 = det.bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width - 1, x2), min(height - 1, y2)

            if det.is_threat:
                color = config.DEPARTMENT_COLORS_BGR.get(det.department, (45, 45, 235))
                thickness = 2
                streak = self.persistence.get_streak(det.label)
                label_text = (
                    f"{det.label.upper()} {det.confidence * 100:.0f}% "
                    f"[{streak}/{self.persistence.required_frames}]"
                )
            else:
                color = (145, 160, 175)
                thickness = 1
                label_text = f"{det.label} {det.confidence * 100:.0f}%"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Corner accents for confirmed or tracked threats
            if det.is_threat:
                corner = max(10, min(22, (x2 - x1) // 5, (y2 - y1) // 5))
                cv2.line(annotated, (x1, y1), (x1 + corner, y1), color, 3)
                cv2.line(annotated, (x1, y1), (x1, y1 + corner), color, 3)
                cv2.line(annotated, (x2, y1), (x2 - corner, y1), color, 3)
                cv2.line(annotated, (x2, y1), (x2, y1 + corner), color, 3)
                cv2.line(annotated, (x1, y2), (x1 + corner, y2), color, 3)
                cv2.line(annotated, (x1, y2), (x1, y2 - corner), color, 3)
                cv2.line(annotated, (x2, y2), (x2 - corner, y2), color, 3)
                cv2.line(annotated, (x2, y2), (x2, y2 - corner), color, 3)

            (tw, th), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
            )
            text_y = max(th + 10, y1 - 6)
            cv2.rectangle(
                annotated,
                (x1, text_y - th - 6),
                (min(width - 1, x1 + tw + 10), text_y + baseline + 2),
                (18, 22, 30),
                -1,
            )
            cv2.putText(
                annotated,
                label_text,
                (x1 + 5, text_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (245, 248, 252) if det.is_threat else (190, 200, 210),
                1,
                cv2.LINE_AA,
            )

        # 2. Top Tactical Telemetry Strip
        bar_h = 44
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (width, bar_h), (12, 16, 24), -1)
        cv2.addWeighted(overlay, 0.80, annotated, 0.20, 0, annotated)
        cv2.line(annotated, (0, bar_h), (width, bar_h), (55, 70, 90), 1)

        mode_str = "SAHI" if self.use_sahi else "YOLO"
        if self.pose_model is not None and self.enable_pose_fall:
            mode_str = f"{mode_str}+POSE"
        device_str = self.device.upper()
        left_info = f"ZONE: {self.camera_zone}"
        right_info = f"DEV: {device_str}  |  MODE: {mode_str}  |  FPS: {fps:5.1f}"

        cv2.putText(
            annotated,
            left_info,
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (240, 245, 250),
            1,
            cv2.LINE_AA,
        )
        (rw, _), _ = cv2.getTextSize(right_info, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 1)
        cv2.putText(
            annotated,
            right_info,
            (max(14, width - rw - 14), 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (130, 225, 175) if self.device == "mps" else (220, 230, 240),
            1,
            cv2.LINE_AA,
        )

        # 3. Bottom Alert Status Banner
        banner_h = 40
        banner_active = now < self._banner_expiry and bool(self._active_banner_text)
        banner_bg = self._active_banner_color if banner_active else (16, 22, 32)
        banner_text = (
            self._active_banner_text
            if banner_active
            else "STATUS: MONITORING NOMINAL  |  KEYS: [S] SAHI  [B] Non-Threats  [Q] Quit"
        )

        footer_overlay = annotated.copy()
        cv2.rectangle(footer_overlay, (0, height - banner_h), (width, height), banner_bg, -1)
        alpha = 0.88 if banner_active else 0.72
        cv2.addWeighted(footer_overlay, alpha, annotated, 1.0 - alpha, 0, annotated)
        cv2.putText(
            annotated,
            banner_text,
            (14, height - 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            1 if not banner_active else 2,
            cv2.LINE_AA,
        )

        return annotated

    def process_frame(
        self,
        frame: np.ndarray,
        fps: float = 0.0,
        async_telegram: bool = True,
    ) -> tuple[np.ndarray, list[Detection], list[IncidentRecord]]:
        """
        Full per-frame pipeline:
        1. Run detection (YOLO or SAHI)
        2. Update temporal persistence filter for monitored threats
        3. Draw tactical HUD overlay
        4. Trigger multi-department alerts for confirmed threats outside cooldown
        """
        now = time.monotonic()
        detections = self.detect_frame(frame)

        # Aggregate highest confidence per monitored threat class in this frame
        frame_threats: dict[str, float] = {}
        for det in detections:
            if det.is_threat:
                prev = frame_threats.get(det.label, 0.0)
                if det.confidence > prev:
                    frame_threats[det.label] = det.confidence

        self.persistence.update(frame_threats)
        annotated = self.draw_tactical_hud(frame, detections, fps=fps, now_monotonic=now)

        dispatched_records: list[IncidentRecord] = []
        mode_str = "SAHI" if self.use_sahi else "YOLO"

        for threat_label, max_conf in frame_threats.items():
            if self.persistence.is_confirmed(threat_label) and self.cooldown.can_alert(threat_label, now):
                self.cooldown.record_alert(threat_label, now)
                dept = resolve_department(threat_label)

                self._active_banner_text = (
                    f"ALERT DISPATCHED: {threat_label.upper()} ({max_conf * 100:.0f}%) "
                    f"-> {dept}"
                )
                self._active_banner_color = config.DEPARTMENT_COLORS_BGR.get(dept, (45, 45, 235))
                self._banner_expiry = now + 6.0

                # Re-render banner onto the evidence snapshot so saved evidence shows alert context
                snapshot_frame = self.draw_tactical_hud(
                    frame, detections, fps=fps, now_monotonic=now
                )
                annotated = snapshot_frame

                record = self.dispatcher.dispatch_alert(
                    annotated_frame=snapshot_frame,
                    threat_type=threat_label,
                    confidence=max_conf,
                    camera_zone=self.camera_zone,
                    inference_mode=mode_str,
                    device=self.device,
                    async_delivery=async_telegram,
                )
                dispatched_records.append(record)

        return annotated, detections, dispatched_records

    def _open_capture(self, source: int | str) -> cv2.VideoCapture:
        """Open webcam or video stream cleanly, using AVFoundation on macOS webcams."""
        if isinstance(source, int) and platform.system() == "Darwin":
            cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(source)

    def run_live(self, source: int | str = config.CAMERA_SOURCE) -> None:
        """Run the interactive real-time OpenCV detection window until 'q' is pressed."""
        cap = self._open_capture(source)
        if not cap.isOpened():
            raise RuntimeError(
                f"Unable to open video source '{source}'. "
                "On macOS, verify Terminal/IDE has Camera permission under "
                "System Settings -> Privacy & Security -> Camera."
            )

        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

        window_name = f"Threat Detection HUD - {self.camera_zone}"
        frame_times: deque[float] = deque(maxlen=30)

        logger.info(
            "Starting live monitoring | Zone='%s' | Device='%s' | Mode='%s' | EmailAlerts=%s | DryRun=%s",
            self.camera_zone,
            self.device.upper(),
            "SAHI" if self.use_sahi else "YOLO",
            self.dispatcher.email_alerts_enabled,
            self.dispatcher.dry_run,
        )

        try:
            while True:
                loop_start = time.perf_counter()
                ret, frame = cap.read()
                if not ret or frame is None:
                    logger.info("End of video stream or empty frame received. Stopping.")
                    break

                elapsed = max(1e-6, time.perf_counter() - loop_start)
                if frame_times:
                    avg_dt = sum(frame_times) / len(frame_times)
                    fps = 1.0 / max(1e-6, avg_dt)
                else:
                    fps = 0.0

                annotated, _, _ = self.process_frame(frame, fps=fps, async_telegram=True)
                frame_times.append(max(elapsed, time.perf_counter() - loop_start))

                cv2.imshow(window_name, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    logger.info("Quit key ('q') pressed. Shutting down cleanly.")
                    break
                if key == ord("s"):
                    new_state = self.set_sahi_enabled(not self.use_sahi)
                    logger.info("Toggled SAHI sliced inference -> %s", new_state)
                if key == ord("b"):
                    self.show_non_threat_boxes = not self.show_non_threat_boxes
                    logger.info("Toggled non-threat boxes -> %s", self.show_non_threat_boxes)
        except KeyboardInterrupt:
            logger.info("Interrupted via Ctrl+C. Shutting down cleanly.")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            # macOS HighGUI needs a brief waitKey pump to close windows immediately
            cv2.waitKey(1)

    def process_video_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        progress_callback: Callable[[int, int], None] | None = None,
        frame_stride: int = 1,
    ) -> dict[str, object]:
        """
        Process an uploaded/local video file frame-by-frame, saving an annotated MP4
        and logging confirmed threats to SQLite. Used by dashboard.py.
        """
        in_path = Path(input_path)
        out_path = Path(output_path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Input video not found: {in_path}")

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {in_path}")

        self.persistence.reset()
        self.cooldown.reset()
        self.bag_tracker.reset()

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 1.0 or src_fps > 120.0:
            src_fps = 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

        # Prefer H.264 ('avc1') for native browser playback in Streamlit, fallback to 'mp4v'
        writer = None
        for fourcc_code in ("avc1", "mp4v"):
            fourcc = cv2.VideoWriter_fourcc(*fourcc_code)
            candidate = cv2.VideoWriter(str(out_path), fourcc, src_fps / max(1, frame_stride), (width, height))
            if candidate.isOpened():
                writer = candidate
                break
            candidate.release()

        if writer is None:
            cap.release()
            raise RuntimeError("Could not initialize OpenCV VideoWriter for annotated output.")

        processed = 0
        frame_idx = 0
        triggered_alerts: list[IncidentRecord] = []
        t0 = time.perf_counter()

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                frame_idx += 1
                if frame_stride > 1 and (frame_idx - 1) % frame_stride != 0:
                    continue

                step_start = time.perf_counter()
                processed += 1
                current_fps = processed / max(1e-6, time.perf_counter() - t0)

                annotated, _, alerts = self.process_frame(
                    frame,
                    fps=current_fps,
                    async_telegram=False,
                )
                if alerts:
                    triggered_alerts.extend(alerts)

                writer.write(annotated)
                if progress_callback and total_frames > 0:
                    progress_callback(min(frame_idx, total_frames), total_frames)
                _ = step_start
        finally:
            cap.release()
            writer.release()

        total_elapsed = max(1e-6, time.perf_counter() - t0)
        return {
            "processed_frames": processed,
            "total_frames": total_frames,
            "avg_fps": round(processed / total_elapsed, 2),
            "alerts_triggered": triggered_alerts,
            "output_path": str(out_path),
            "device": self.device.upper(),
            "inference_mode": "SAHI" if self.use_sahi else "YOLO",
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated Public-Space Threat Detection & Response Engine"
    )
    parser.add_argument(
        "--source",
        default=str(config.CAMERA_SOURCE),
        help="Camera index (e.g. 0), RTSP stream URL, or local video file path.",
    )
    parser.add_argument(
        "--zone",
        default=config.CAMERA_ZONE,
        help="Human-readable camera zone name for HUD and SQLite logging.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=config.CONFIDENCE_THRESHOLD,
        help="Minimum detection confidence threshold (0.0 - 1.0).",
    )
    parser.add_argument(
        "--persistence",
        type=int,
        default=config.PERSISTENCE_FRAMES,
        help="Consecutive frames required before triggering an alert.",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=config.ALERT_COOLDOWN_SECONDS,
        help="Per-class cooldown duration in seconds.",
    )
    parser.add_argument(
        "--sahi",
        action="store_true",
        default=config.USE_SAHI,
        help="Enable SAHI sliced inference for small objects in crowded frames.",
    )
    parser.add_argument(
        "--no-open-vocab",
        action="store_true",
        help="Disable YOLO-World v2 open-vocabulary mode and use standard YOLO weights.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=config.INFERENCE_IMGSZ,
        help="Inference image resolution (e.g. 640 or 960 for small weapons).",
    )
    parser.add_argument(
        "--live-alerts",
        "--live-telegram",
        dest="live_alerts",
        action="store_true",
        help="Disable dry-run mode and send live Gmail SMTP & Telegram security alerts.",
    )
    parser.add_argument(
        "--no-pose",
        action="store_true",
        help="Disable pose-based fallen-person / health-emergency detection.",
    )
    parser.add_argument(
        "--show-all",
        action="store_true",
        help="Show non-threat bounding boxes (e.g., person, cell phone) in the HUD.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source: int | str = int(args.source) if args.source.isdigit() else args.source
    dry_run = False if args.live_alerts else config.DRY_RUN_ALERTS

    engine = ThreatDetectorEngine(
        camera_zone=args.zone,
        confidence_threshold=args.conf,
        persistence_frames=args.persistence,
        cooldown_seconds=args.cooldown,
        use_sahi=args.sahi,
        use_open_vocab=False if args.no_open_vocab else config.USE_OPEN_VOCAB,
        imgsz=args.imgsz,
        dry_run_alerts=dry_run,
        enable_pose_fall=not args.no_pose,
        show_non_threat_boxes=args.show_all,
    )
    engine.run_live(source=source)


if __name__ == "__main__":
    main()
