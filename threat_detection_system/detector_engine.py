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
import ssl
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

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
    extract_photo_metadata,
    format_live_local_timestamp,
    is_monitored_threat,
    normalize_threat_label,
    play_threat_alert_sound,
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


def _box_containment(
    inner_box: tuple[int, int, int, int],
    outer_box: tuple[int, int, int, int],
) -> float:
    """Fraction of inner_box area covered by outer_box."""
    ix1, iy1, ix2, iy2 = inner_box
    ox1, oy1, ox2, oy2 = outer_box
    inter_w = max(0, min(ix2, ox2) - max(ix1, ox1))
    inter_h = max(0, min(iy2, oy2) - max(iy1, oy1))
    inner_area = max(1, (ix2 - ix1) * (iy2 - iy1))
    return float((inter_w * inter_h) / inner_area)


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

    def __init__(
        self,
        required_frames: int = config.PERSISTENCE_FRAMES,
        class_required_frames: dict[str, int] | None = None,
    ) -> None:
        self.required_frames = max(1, int(required_frames))
        self.class_required_frames: dict[str, int] = (
            {k: max(1, int(v)) for k, v in class_required_frames.items()}
            if class_required_frames is not None
            else {"unhealthy_person": max(1, int(config.UNHEALTHY_PERSISTENCE_FRAMES))}
        )
        self._streaks: dict[str, int] = {}

    def get_required_frames(self, label: str) -> int:
        return max(1, int(self.class_required_frames.get(label, self.required_frames)))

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
        return self._streaks.get(label, 0) >= self.get_required_frames(label)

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


def _bbox_proximity(
    bag_box: tuple[int, int, int, int],
    person_box: tuple[int, int, int, int],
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
    min_conf: float = 0.30,
) -> tuple[float, float] | None:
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
    bbox: tuple[int, int, int, int],
    keypoints_xy: Sequence[Sequence[float]],
    keypoints_conf: Sequence[float],
    torso_angle_threshold: float = config.FALL_TORSO_ANGLE_DEG,
    aspect_threshold: float = config.FALL_ASPECT_RATIO_THRESHOLD,
) -> tuple[bool, float, bool]:
    """
    Evaluate COCO-17 pose keypoints and bounding box geometry to detect a fallen person.
    Returns (is_fallen, confidence, has_lower_body_landmarks).
    Requires lower-body landmarks (hips, knees, or ankles) so desk/upper-body
    webcam shots are never misclassified as falls.
    """
    x1, y1, x2, y2 = bbox
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    aspect = w / float(h)

    head_pt = _mean_visible_point(keypoints_xy, keypoints_conf, (0, 1, 2, 3, 4))
    shoulder_pt = _mean_visible_point(keypoints_xy, keypoints_conf, (5, 6))
    hip_pt = _mean_visible_point(keypoints_xy, keypoints_conf, (11, 12))
    leg_pt = _mean_visible_point(keypoints_xy, keypoints_conf, (13, 14, 15, 16))

    if hip_pt is None and leg_pt is None:
        return False, 0.0, False

    # If legs are not visible and head sits clearly upright above shoulders, treat as seated/cropped
    if leg_pt is None and head_pt is not None and shoulder_pt is not None:
        if (shoulder_pt[1] - head_pt[1]) >= 0.15 * h:
            return False, 0.0, False

    torso_angle_deg: float | None = None
    if shoulder_pt is not None and hip_pt is not None:
        dx = abs(shoulder_pt[0] - hip_pt[0])
        dy = abs(shoulder_pt[1] - hip_pt[1])
        torso_angle_deg = math.degrees(math.atan2(dx, max(1e-3, dy)))

    body_anchor_top = head_pt or shoulder_pt
    body_anchor_bot = leg_pt or hip_pt
    full_body_angle_deg: float | None = None
    if body_anchor_top is not None and body_anchor_bot is not None:
        dx = abs(body_anchor_top[0] - body_anchor_bot[0])
        dy = abs(body_anchor_top[1] - body_anchor_bot[1])
        full_body_angle_deg = math.degrees(math.atan2(dx, max(1e-3, dy)))

    if torso_angle_deg is not None and torso_angle_deg >= torso_angle_threshold:
        if aspect >= 0.95 or (full_body_angle_deg is not None and full_body_angle_deg >= torso_angle_threshold * 0.9):
            score = min(0.95, 0.65 + (torso_angle_deg - torso_angle_threshold) / 100.0)
            return True, round(score, 3), True

    if full_body_angle_deg is not None and full_body_angle_deg >= torso_angle_threshold and aspect >= aspect_threshold:
        score = min(0.92, 0.62 + (full_body_angle_deg - torso_angle_threshold) / 100.0)
        return True, round(score, 3), True

    if aspect >= max(1.35, aspect_threshold) and body_anchor_top is not None and hip_pt is not None:
        if body_anchor_top[1] >= hip_pt[1] - 0.25 * h:
            return True, round(min(0.88, 0.60 + (aspect - 1.35) * 0.15), 3), True

    # Rule 4: Foreshortened / curled floor collapse (person curled or fallen toward camera)
    if (
        leg_pt is not None
        and body_anchor_top is not None
        and w >= 0.90 * h
        and (
            (leg_pt[1] - body_anchor_top[1]) <= 0.42 * h
            or (hip_pt is not None and body_anchor_top[1] >= hip_pt[1] - 0.18 * h)
        )
    ):
        compression = max(0.0, 0.45 - (leg_pt[1] - body_anchor_top[1]) / max(1.0, float(h)))
        return True, round(min(0.86, 0.60 + compression * 0.8), 3), True

    return False, 0.0, True


def is_person_unhealthy(
    bbox: tuple[int, int, int, int],
    keypoints_xy: Sequence[Sequence[float]],
    keypoints_conf: Sequence[float],
    slump_angle_threshold: float = config.UNHEALTHY_TORSO_SLUMP_DEG,
) -> tuple[bool, float, str]:
    """
    Detect non-fallen medical distress postures (seated collapse, unconscious slump,
    severe doubled-over pain, or two-handed chest/head clutching while bowed) using
    COCO-17 keypoints without flagging normal desk work or single-hand face touches.
    """
    x1, y1, x2, y2 = bbox
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    diag = max(1.0, math.hypot(w, h))

    head_pt = _mean_visible_point(keypoints_xy, keypoints_conf, (0, 1, 2, 3, 4), min_conf=0.30)
    shoulder_pt = _mean_visible_point(keypoints_xy, keypoints_conf, (5, 6), min_conf=0.30)
    hip_pt = _mean_visible_point(keypoints_xy, keypoints_conf, (11, 12), min_conf=0.35)
    leg_pt = _mean_visible_point(keypoints_xy, keypoints_conf, (13, 14, 15, 16), min_conf=0.30)

    torso_angle_deg: float | None = None
    if shoulder_pt is not None and hip_pt is not None:
        dx = abs(shoulder_pt[0] - hip_pt[0])
        dy = abs(shoulder_pt[1] - hip_pt[1])
        torso_angle_deg = math.degrees(math.atan2(dx, max(1e-3, dy)))

    # Cue 1: Severe unconscious head drop (head collapsed down to or below shoulder line)
    if head_pt is not None and shoulder_pt is not None:
        head_drop = head_pt[1] - shoulder_pt[1]
        if head_drop >= -0.02 * h and (hip_pt is not None or w >= 0.45 * h):
            score = min(0.88, 0.62 + max(0.0, head_drop / max(1.0, float(h))) * 0.9)
            return True, round(score, 3), "head_slump"

    # Cue 2: Severe torso hunch / doubled-over posture while seated or standing
    if (
        torso_angle_deg is not None
        and slump_angle_threshold <= torso_angle_deg < config.FALL_TORSO_ANGLE_DEG
        and shoulder_pt is not None
        and hip_pt is not None
    ):
        head_low = head_pt is not None and (shoulder_pt[1] - head_pt[1]) <= 0.12 * h
        doubled_over = (hip_pt[1] - shoulder_pt[1]) <= 0.30 * h
        if (leg_pt is not None or head_low) and (head_low or doubled_over):
            score = min(0.86, 0.58 + (torso_angle_deg - slump_angle_threshold) / 80.0)
            return True, round(score, 3), "torso_slump"

    # Cue 3: Two-handed chest or head clutching paired with bowed/hunched posture
    if len(keypoints_xy) > 10 and len(keypoints_conf) > 10 and shoulder_pt is not None:
        l_wrist_ok = float(keypoints_conf[9]) >= 0.30
        r_wrist_ok = float(keypoints_conf[10]) >= 0.30
        if l_wrist_ok and r_wrist_ok:
            lw = (float(keypoints_xy[9][0]), float(keypoints_xy[9][1]))
            rw = (float(keypoints_xy[10][0]), float(keypoints_xy[10][1]))
            posture_bowed = (
                (head_pt is not None and (shoulder_pt[1] - head_pt[1]) <= 0.10 * h)
                or (torso_angle_deg is not None and torso_angle_deg >= max(22.0, slump_angle_threshold * 0.65))
            )
            if posture_bowed:
                chest_pt = (
                    (shoulder_pt[0] + hip_pt[0]) * 0.5 if hip_pt is not None else shoulder_pt[0],
                    (shoulder_pt[1] + hip_pt[1]) * 0.5 if hip_pt is not None else (shoulder_pt[1] + 0.18 * h),
                )
                near_chest = (
                    math.hypot(lw[0] - chest_pt[0], lw[1] - chest_pt[1]) <= 0.24 * diag
                    and math.hypot(rw[0] - chest_pt[0], rw[1] - chest_pt[1]) <= 0.24 * diag
                )
                near_head = head_pt is not None and (
                    math.hypot(lw[0] - head_pt[0], lw[1] - head_pt[1]) <= 0.22 * diag
                    and math.hypot(rw[0] - head_pt[0], rw[1] - head_pt[1]) <= 0.22 * diag
                )
                if near_chest or near_head:
                    return True, 0.72, "distress_clutch"

    return False, 0.0, ""


class FallVelocityTracker:
    """
    Detects sudden downward collapse across consecutive frames by tracking
    head/shoulder vertical velocity for IoU-matched people and confirming low ending posture.
    """

    def __init__(self, max_history: int = 8) -> None:
        self.max_history = max(3, int(max_history))
        self._tracks: list[dict[str, object]] = []

    def update(
        self,
        samples: Sequence[tuple[tuple[int, int, int, int], float | None]],
    ) -> list[tuple[int, int, int, int, float]]:
        """
        Update tracked people with (bbox, upper_body_y) pairs for the current frame.
        Returns list of (x1, y1, x2, y2, confidence) boxes experiencing a rapid collapse.
        """
        rapid_falls: list[tuple[int, int, int, int, float]] = []
        matched_tracks: set[int] = set()

        for bbox, upper_y in samples:
            if upper_y is None:
                continue
            x1, y1, x2, y2 = bbox
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            aspect = w / float(h)
            track_y = float(upper_y)

            best_idx = -1
            best_iou = 0.25
            for idx, tr in enumerate(self._tracks):
                if idx in matched_tracks:
                    continue
                iou = compute_iou(bbox, tr["bbox"])  # type: ignore[arg-type]
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx >= 0:
                matched_tracks.add(best_idx)
                tr = self._tracks[best_idx]
                hist: deque[tuple[float, int]] = tr["history"]  # type: ignore[assignment]
                baseline_y = min(item[0] for item in hist)
                baseline_h = max(item[1] for item in hist)
                drop_px = track_y - baseline_y
                min_drop = max(28.0, 0.22 * max(h, baseline_h))
                height_collapsed = h <= 0.75 * max(1, baseline_h)
                ending_low = aspect >= 0.88 or height_collapsed or track_y >= (y1 + 0.42 * h)
                if drop_px >= min_drop and ending_low:
                    conf = min(0.90, 0.62 + (drop_px / max(1.0, float(baseline_h))) * 0.35)
                    rapid_falls.append((x1, y1, x2, y2, round(conf, 3)))

                hist.append((track_y, h))
                tr["bbox"] = bbox
                tr["missed"] = 0
            else:
                hist = deque([(track_y, h)], maxlen=self.max_history)
                self._tracks.append({"bbox": bbox, "history": hist, "missed": 0})
                matched_tracks.add(len(self._tracks) - 1)

        surviving: list[dict[str, object]] = []
        for idx, tr in enumerate(self._tracks):
            if idx not in matched_tracks:
                tr["missed"] = int(tr["missed"]) + 1  # type: ignore[arg-type]
            if int(tr["missed"]) <= 3:  # type: ignore[arg-type]
                surviving.append(tr)
        self._tracks = surviving
        return rapid_falls

    def reset(self) -> None:
        self._tracks.clear()


class FlameFlickerDetector:
    """
    Lightweight temporal flame detector pairing high-luminance HSV/YCrCb flame
    color criteria with frame-to-frame flicker so static orange objects do not trigger.
    """

    def __init__(self) -> None:
        self._prev_gray: np.ndarray | None = None

    def detect(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        frame_area = max(1, h * w)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return []

        motion = cv2.absdiff(gray, self._prev_gray)
        self._prev_gray = gray

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        b_ch, g_ch, r_ch = cv2.split(frame)
        cr_ch = ycrcb[:, :, 1].astype(np.int16)
        cb_ch = ycrcb[:, :, 2].astype(np.int16)

        hue_ok = (hsv[:, :, 0] <= 26) | (hsv[:, :, 0] >= 170)
        sat_ok = hsv[:, :, 1] >= 135
        val_ok = hsv[:, :, 2] >= 225
        rgb_ok = (r_ch >= 230) & (r_ch > g_ch) & (g_ch >= b_ch)
        ycrcb_ok = (cr_ch - cb_ch) >= 34

        flame_mask = (hue_ok & sat_ok & val_ok & rgb_ok & ycrcb_ok).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        flame_mask = cv2.morphologyEx(flame_mask, cv2.MORPH_CLOSE, kernel)
        flame_mask = cv2.dilate(flame_mask, kernel, iterations=1)

        contours, _ = cv2.findContours(flame_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            area_ratio = area / frame_area
            if area_ratio < 0.0018 or area_ratio > 0.18:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            roi_motion = motion[y : y + bh, x : x + bw]
            roi_val = hsv[y : y + bh, x : x + bw, 2]
            roi_mask = flame_mask[y : y + bh, x : x + bw] > 0
            if not np.any(roi_mask):
                continue

            # Require self-luminous flame peak (V >= 245) to reject lit wooden doors/walls
            if float(np.percentile(roi_val[roi_mask], 90)) < 245.0:
                continue

            flicker_ratio = float(np.mean(roi_motion[roi_mask] >= 20))
            if flicker_ratio < 0.18:
                continue

            conf = round(min(0.86, 0.44 + flicker_ratio * 0.45 + min(0.15, area_ratio * 2.0)), 3)
            detections.append(
                Detection(
                    label="fire",
                    confidence=conf,
                    bbox=(x, y, x + bw, y + bh),
                    department=resolve_department("fire"),
                    is_threat=True,
                )
            )
        return detections

    def reset(self) -> None:
        self._prev_gray = None


class UnattendedBagTracker:
    """Tracks bags across frames and flags ones left without a nearby person."""

    BAG_LABELS = {"backpack", "suitcase", "handbag"}

    def __init__(self, required_frames: int = config.UNATTENDED_BAG_FRAMES) -> None:
        self.required_frames = max(1, int(required_frames))
        self._tracks: list[dict[str, object]] = []

    def update(
        self,
        bag_detections: list[Detection],
        person_boxes: list[tuple[int, int, int, int]],
    ) -> list[Detection]:
        matched_indices: set[int] = set()
        promoted: list[Detection] = []

        for bag in bag_detections:
            best_idx = -1
            best_iou = 0.25
            for idx, track in enumerate(self._tracks):
                if idx in matched_indices:
                    continue
                iou = compute_iou(bag.bbox, track["bbox"])  # type: ignore[arg-type]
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

        surviving: list[dict[str, object]] = []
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
        camera_zone: str | None = None,
        confidence_threshold: float = config.CONFIDENCE_THRESHOLD,
        persistence_frames: int = config.PERSISTENCE_FRAMES,
        cooldown_seconds: float = config.ALERT_COOLDOWN_SECONDS,
        use_sahi: bool = config.USE_SAHI,
        use_open_vocab: bool = config.USE_OPEN_VOCAB,
        imgsz: int = config.INFERENCE_IMGSZ,
        dry_run_alerts: bool = config.DRY_RUN_ALERTS,
        model_path_override: str | None = None,
        dispatcher: AlertDispatcher | None = None,
        enable_pose_fall: bool = config.ENABLE_POSE_FALL_DETECTION,
        enable_unhealthy_person: bool = config.ENABLE_UNHEALTHY_PERSON_DETECTION,
        enable_flame_assist: bool = config.ENABLE_FIRE_FLICKER_DETECTION,
        enable_unattended_bag: bool = config.ENABLE_UNATTENDED_BAG_DETECTION,
        show_non_threat_boxes: bool = config.SHOW_NON_THREAT_BOXES,
        enable_alert_sound: bool = config.ENABLE_ALERT_SOUND,
    ) -> None:
        config.ensure_directories()

        self.location_info = config.get_live_location()
        self.camera_zone = (
            camera_zone.strip()
            if camera_zone and camera_zone.strip() and camera_zone.strip().upper() != "AUTO"
            else config.get_default_camera_zone()
        )
        self.confidence_threshold = float(confidence_threshold)
        self.use_sahi = bool(use_sahi)
        self.use_open_vocab = bool(use_open_vocab)
        self.imgsz = max(320, int(imgsz))
        self.enable_pose_fall = bool(enable_pose_fall)
        self.enable_unhealthy_person = bool(enable_unhealthy_person)
        self.enable_flame_assist = bool(enable_flame_assist)
        self.enable_unattended_bag = bool(enable_unattended_bag)
        self.show_non_threat_boxes = bool(show_non_threat_boxes)
        self.enable_alert_sound = bool(enable_alert_sound)
        self.device = config.get_compute_device()
        self.dispatcher = dispatcher or AlertDispatcher(dry_run=dry_run_alerts)
        self.persistence = TemporalPersistenceFilter(required_frames=persistence_frames)
        self.cooldown = PerClassCooldownTimer(cooldown_seconds=cooldown_seconds)
        self.flame_detector = FlameFlickerDetector()
        self.bag_tracker = UnattendedBagTracker(required_frames=config.UNATTENDED_BAG_FRAMES)
        self.fall_velocity_tracker = FallVelocityTracker()
        self._active_medical_skeletons: list[
            tuple[Sequence[Sequence[float]], Sequence[float], tuple[int, int, int]]
        ] = []

        if model_path_override:
            self.model_path = model_path_override
            self.is_custom_model = Path(model_path_override).is_file()
        else:
            self.model_path, self.is_custom_model = config.resolve_model_path()

        self.yolo_model: YOLO | None = None
        self.pose_model: YOLO | None = None
        self.sahi_model = None
        self.is_open_vocab_active: bool = False
        self._has_baked_open_vocab: bool = False
        self._active_banner_text: str = ""
        self._active_banner_color: tuple[int, int, int] = (45, 45, 235)
        self._banner_expiry: float = 0.0

        self._load_models()

    def _load_models(self) -> None:
        """
        Model loading priority:
        1. Custom fine-tuned weights at models/best.pt (highest accuracy)
        2. Pre-baked offline open-vocabulary YOLO-World v2 at models/threat_world_v2m.pt
        3. Dynamic YOLO-World v2 (with certifi SSL context for CLIP download)
        4. Upgraded medium YOLO fallback (yolo26m.pt / yolo11m.pt)
        Plus optional yolo26n-pose.pt for fallen-person medical emergency detection.
        """
        if self.is_custom_model:
            logger.info("Loading custom trained model '%s' on device '%s'...", self.model_path, self.device)
            self.yolo_model = YOLO(self.model_path)
            self.is_open_vocab_active = False
        elif self.use_open_vocab and (
            config.OPEN_VOCAB_BAKED_PATH.is_file() or config.THREAT_YOLOE_PATH.is_file()
        ):
            baked_path = (
                config.OPEN_VOCAB_BAKED_PATH
                if config.OPEN_VOCAB_BAKED_PATH.is_file()
                else config.THREAT_YOLOE_PATH
            )
            logger.info(
                "Loading offline open-vocabulary threat model '%s' on device '%s'...",
                baked_path,
                self.device,
            )
            self.yolo_model = YOLO(str(baked_path))
            self.model_path = str(baked_path)
            self.is_open_vocab_active = True
            self._has_baked_open_vocab = True
        elif self.use_open_vocab and YOLOWorld is not None:
            try:
                try:
                    import certifi
                    ssl._create_default_https_context = lambda *a, **kw: ssl.create_default_context(
                        cafile=certifi.where()
                    )
                except Exception:
                    pass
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
                    "Open-vocabulary YOLO-World unavailable (%s). Falling back to '%s'.",
                    exc,
                    self.model_path,
                )
                self._load_standard_fallback()
        else:
            self._load_standard_fallback()

        if self.enable_pose_fall or self.enable_unhealthy_person:
            pose_source = str(config.POSE_MODEL_PATH) if config.POSE_MODEL_PATH.is_file() else "yolo26n-pose.pt"
            try:
                logger.info("Loading pose medical-emergency model '%s'...", pose_source)
                self.pose_model = YOLO(pose_source)
            except Exception as exc:
                logger.warning(
                    "Could not load pose detector '%s' (%s). Continuing without pose medical analysis.",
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

    def _predict_with_mps_fallback(self, model: YOLO, frame: np.ndarray, conf: float):
        """Run Ultralytics prediction on configured device, falling back to CPU on MPS errors."""
        try:
            return model.predict(
                source=frame,
                conf=conf,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            if self.device == "mps":
                logger.warning("MPS inference error (%s); retrying on CPU.", exc)
                self.device = "cpu"
                return model.predict(
                    source=frame,
                    conf=conf,
                    imgsz=self.imgsz,
                    device="cpu",
                    verbose=False,
                )
            raise

    def _predict_standard_yolo(self, frame: np.ndarray) -> list[Detection]:
        assert self.yolo_model is not None
        # Query slightly below base threshold so distractors can participate in IoU suppression
        query_conf = max(0.20, min(self.confidence_threshold, 0.35))
        results = self._predict_with_mps_fallback(self.yolo_model, frame, query_conf)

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

    def _predict_pose_falls(
        self, frame: np.ndarray
    ) -> tuple[list[Detection], list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
        """
        Run pose estimation to detect fallen people and unhealthy distress postures
        (medical emergencies), returning (medical_detections, all_person_boxes, upright_person_boxes).
        """
        self._active_medical_skeletons = []
        if self.pose_model is None or (not self.enable_pose_fall and not self.enable_unhealthy_person):
            return [], [], []

        pose_conf = min(config.POSE_CONFIDENCE_THRESHOLD, self.confidence_threshold)
        results = self._predict_with_mps_fallback(self.pose_model, frame, pose_conf)
        if not results or results[0].boxes is None:
            return [], [], []

        result = results[0]
        kpts_xy = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else None
        kpts_conf = (
            result.keypoints.conf.cpu().numpy()
            if result.keypoints is not None and result.keypoints.conf is not None
            else None
        )

        medical_detections: list[Detection] = []
        person_boxes: list[tuple[int, int, int, int]] = []
        upright_boxes: list[tuple[int, int, int, int]] = []
        velocity_samples: list[tuple[tuple[int, int, int, int], float | None]] = []
        static_fallen_boxes: list[tuple[int, int, int, int]] = []
        med_color = config.DEPARTMENT_COLORS_BGR.get(
            resolve_department("fallen_person"), (255, 165, 30)
        )

        for idx, box in enumerate(result.boxes):
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            bbox = (x1, y1, x2, y2)
            person_boxes.append(bbox)

            if kpts_xy is None or kpts_conf is None or idx >= len(kpts_xy):
                velocity_samples.append((bbox, None))
                continue

            person_kpts = kpts_xy[idx]
            person_kconf = kpts_conf[idx]
            head_pt = _mean_visible_point(person_kpts, person_kconf, (0, 1, 2, 3, 4), min_conf=0.30)
            shoulder_pt = _mean_visible_point(person_kpts, person_kconf, (5, 6), min_conf=0.30)
            upper_y = (
                head_pt[1]
                if head_pt is not None
                else (shoulder_pt[1] if shoulder_pt is not None else None)
            )
            velocity_samples.append((bbox, upper_y))

            fallen = False
            fall_conf = 0.0
            if self.enable_pose_fall:
                fallen, fall_conf, _ = is_person_fallen(bbox, person_kpts, person_kconf)

            if fallen:
                det_conf = min(0.98, max(fall_conf, float(box.conf[0].item()) * fall_conf))
                static_fallen_boxes.append(bbox)
                medical_detections.append(
                    Detection(
                        label="fallen_person",
                        confidence=det_conf,
                        bbox=bbox,
                        department=resolve_department("fallen_person"),
                        is_threat=True,
                    )
                )
                self._active_medical_skeletons.append((person_kpts, person_kconf, med_color))
                continue

            unhealthy = False
            unhealthy_conf = 0.0
            if self.enable_unhealthy_person:
                unhealthy, unhealthy_conf, _ = is_person_unhealthy(bbox, person_kpts, person_kconf)

            if unhealthy:
                det_conf = min(0.96, max(unhealthy_conf, float(box.conf[0].item()) * unhealthy_conf))
                medical_detections.append(
                    Detection(
                        label="unhealthy_person",
                        confidence=det_conf,
                        bbox=bbox,
                        department=resolve_department("unhealthy_person"),
                        is_threat=True,
                    )
                )
                self._active_medical_skeletons.append((person_kpts, person_kconf, med_color))
            else:
                upright_boxes.append(bbox)

        if self.enable_pose_fall and velocity_samples:
            for fx1, fy1, fx2, fy2, vconf in self.fall_velocity_tracker.update(velocity_samples):
                fbox = (fx1, fy1, fx2, fy2)
                if any(compute_iou(fbox, sb) >= 0.45 for sb in static_fallen_boxes):
                    continue
                medical_detections.append(
                    Detection(
                        label="fallen_person",
                        confidence=vconf,
                        bbox=fbox,
                        department=resolve_department("fallen_person"),
                        is_threat=True,
                    )
                )

        return medical_detections, person_boxes, upright_boxes

    @staticmethod
    def _deduplicate_detections(detections: list[Detection], iou_threshold: float = 0.45) -> list[Detection]:
        """Suppress duplicate overlapping detections of the same label, keeping highest confidence."""
        ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
        kept: list[Detection] = []
        for candidate in ordered:
            if any(
                existing.label == candidate.label and compute_iou(existing.bbox, candidate.bbox) >= iou_threshold
                for existing in kept
            ):
                continue
            kept.append(candidate)
        return kept

    def detect_frame(self, frame: np.ndarray) -> list[Detection]:
        """Run primary YOLO/SAHI + pose fall detection + flame flicker + unattended-bag check."""
        use_sahi_now = self.use_sahi and (not self.is_open_vocab_active or self._has_baked_open_vocab)
        primary = self._predict_sahi(frame) if use_sahi_now else self._predict_standard_yolo(frame)

        fall_detections, pose_persons, upright_boxes = self._predict_pose_falls(frame)

        # Suppress low-confidence open-vocab fallen_person predictions contradicted by pose
        filtered_primary: list[Detection] = []
        for det in primary:
            if (
                det.label == "fallen_person"
                and det.confidence < 0.65
                and any(
                    max(compute_iou(det.bbox, ubox), _box_containment(det.bbox, ubox)) >= 0.45
                    for ubox in upright_boxes
                )
            ):
                continue
            filtered_primary.append(det)

        combined = filtered_primary + fall_detections

        if self.enable_flame_assist:
            combined.extend(self.flame_detector.detect(frame))

        if self.enable_unattended_bag:
            bag_detections = [
                d for d in filtered_primary if d.label in UnattendedBagTracker.BAG_LABELS
            ]
            person_boxes = pose_persons + [d.bbox for d in filtered_primary if d.label == "person"]
            combined.extend(self.bag_tracker.update(bag_detections, person_boxes))

        return self._deduplicate_detections(combined)

    def draw_tactical_hud(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        fps: float,
        now_monotonic: float | None = None,
        timestamp_text: str | None = None,
        location_text: str | None = None,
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
                req_frames = self.persistence.get_required_frames(det.label)
                label_text = (
                    f"{det.label.upper()} {det.confidence * 100:.0f}% "
                    f"[{streak}/{req_frames}]"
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

        # Subtle medical-emergency pose skeleton overlay for fallen / unhealthy alerts
        skeleton_pairs = (
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16), (0, 5), (0, 6),
        )
        for kpts, kconf, sk_color in self._active_medical_skeletons:
            for i_a, i_b in skeleton_pairs:
                if i_a < len(kpts) and i_b < len(kpts) and i_a < len(kconf) and i_b < len(kconf):
                    if float(kconf[i_a]) >= 0.30 and float(kconf[i_b]) >= 0.30:
                        pt_a = (int(round(kpts[i_a][0])), int(round(kpts[i_a][1])))
                        pt_b = (int(round(kpts[i_b][0])), int(round(kpts[i_b][1])))
                        cv2.line(annotated, pt_a, pt_b, sk_color, 2, cv2.LINE_AA)
            for kp_idx in range(min(len(kpts), len(kconf))):
                if float(kconf[kp_idx]) >= 0.30:
                    pt = (int(round(kpts[kp_idx][0])), int(round(kpts[kp_idx][1])))
                    cv2.circle(annotated, pt, 3, (240, 248, 255), -1, cv2.LINE_AA)

        # 2. Top Tactical Telemetry Strip
        bar_h = 44
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (width, bar_h), (12, 16, 24), -1)
        cv2.addWeighted(overlay, 0.80, annotated, 0.20, 0, annotated)
        cv2.line(annotated, (0, bar_h), (width, bar_h), (55, 70, 90), 1)

        mode_str = "SAHI" if self.use_sahi else "YOLO"
        if self.pose_model is not None and (self.enable_pose_fall or self.enable_unhealthy_person):
            mode_str = f"{mode_str}+POSE"
        device_str = self.device.upper()
        loc_display = location_text or self.camera_zone
        time_display = timestamp_text or format_live_local_timestamp()
        right_info = f"DEV: {device_str} | {mode_str} | FPS: {fps:4.1f}"
        (rw, _), _ = cv2.getTextSize(right_info, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)

        left_info = f"LOC: {loc_display} | {time_display}"
        max_left_w = max(160, width - rw - 40)
        while len(left_info) > 20:
            (lw, _), _ = cv2.getTextSize(left_info, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            if lw <= max_left_w:
                break
            if len(loc_display) > 12:
                loc_display = loc_display[: max(8, len(loc_display) - 4)].rstrip() + "..."
                left_info = f"LOC: {loc_display} | {time_display}"
            else:
                left_info = left_info[:-4] + "..."

        cv2.putText(
            annotated,
            left_info,
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (240, 245, 250),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            right_info,
            (max(14, width - rw - 14), 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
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
        timestamp_override: str | None = None,
        location_override: str | None = None,
        location_coords: str = "",
        maps_url: str = "",
        play_sound: bool | None = None,
    ) -> tuple[np.ndarray, list[Detection], list[IncidentRecord]]:
        """
        Full per-frame pipeline:
        1. Run detection (YOLO or SAHI)
        2. Update temporal persistence filter for monitored threats
        3. Draw tactical HUD overlay with live local time and location
        4. Trigger multi-department alerts for confirmed threats outside cooldown
        """
        now = time.monotonic()
        live_ts = timestamp_override or format_live_local_timestamp()
        eff_location = location_override or self.camera_zone
        eff_coords = location_coords or self.location_info.get("coords", "")
        eff_maps = maps_url or self.location_info.get("maps_url", "")
        detections = self.detect_frame(frame)

        # Aggregate highest confidence per monitored threat class in this frame
        frame_threats: dict[str, float] = {}
        for det in detections:
            if det.is_threat:
                prev = frame_threats.get(det.label, 0.0)
                if det.confidence > prev:
                    frame_threats[det.label] = det.confidence

        self.persistence.update(frame_threats)
        annotated = self.draw_tactical_hud(
            frame,
            detections,
            fps=fps,
            now_monotonic=now,
            timestamp_text=live_ts,
            location_text=eff_location,
        )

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
                    frame,
                    detections,
                    fps=fps,
                    now_monotonic=now,
                    timestamp_text=live_ts,
                    location_text=eff_location,
                )
                annotated = snapshot_frame

                record = self.dispatcher.dispatch_alert(
                    annotated_frame=snapshot_frame,
                    threat_type=threat_label,
                    confidence=max_conf,
                    camera_zone=eff_location,
                    inference_mode=mode_str,
                    device=self.device,
                    async_delivery=async_telegram,
                    captured_timestamp=live_ts,
                    location_coords=eff_coords,
                    maps_url=eff_maps,
                )
                dispatched_records.append(record)

        should_play_sound = (
            (self.enable_alert_sound and bool(async_telegram))
            if play_sound is None
            else bool(play_sound)
        )
        if should_play_sound and (
            dispatched_records
            or any(self.persistence.is_confirmed(lbl) for lbl in frame_threats)
        ):
            play_threat_alert_sound()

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
        self.flame_detector.reset()
        self.bag_tracker.reset()
        self.fall_velocity_tracker.reset()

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

    def process_image_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        prefer_photo_metadata: bool = True,
    ) -> dict[str, object]:
        """
        Analyze an uploaded/local photo, extract embedded EXIF capture time and GPS
        location (falling back to live local time & live geolocation), stamp them
        onto the annotated image, and dispatch alerts for detected threats.
        """
        in_path = Path(input_path)
        out_path = Path(output_path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Input photo not found: {in_path}")

        frame = cv2.imread(str(in_path))
        if frame is None:
            raise RuntimeError(f"Failed to decode image file: {in_path}")

        meta = extract_photo_metadata(in_path) if prefer_photo_metadata else {}
        capture_ts = meta.get("timestamp") or format_live_local_timestamp()
        loc_label = meta.get("location_label") or self.camera_zone
        coords = meta.get("coords") or self.location_info.get("coords", "")
        maps_url = meta.get("maps_url") or self.location_info.get("maps_url", "")

        orig_required = self.persistence.required_frames
        orig_class_required = dict(self.persistence.class_required_frames)
        self.persistence.reset()
        self.cooldown.reset()
        self.fall_velocity_tracker.reset()
        self.persistence.required_frames = 1
        self.persistence.class_required_frames = {k: 1 for k in orig_class_required}
        try:
            annotated, detections, alerts = self.process_frame(
                frame,
                fps=0.0,
                async_telegram=False,
                timestamp_override=capture_ts,
                location_override=loc_label,
                location_coords=coords,
                maps_url=maps_url,
            )
        finally:
            self.persistence.required_frames = orig_required
            self.persistence.class_required_frames = orig_class_required
            self.persistence.reset()
            self.fall_velocity_tracker.reset()

        cv2.imwrite(str(out_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return {
            "detections": detections,
            "alerts_triggered": alerts,
            "output_path": str(out_path),
            "timestamp": capture_ts,
            "timestamp_source": meta.get("timestamp_source", "live"),
            "location": loc_label,
            "coords": coords,
            "maps_url": maps_url,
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
        default=None,
        help="Camera zone/location override (defaults to auto-detected live location).",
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
        "--no-unhealthy",
        action="store_true",
        help="Disable seated/standing unhealthy distress posture detection.",
    )
    parser.add_argument(
        "--no-flame-assist",
        action="store_true",
        help="Disable temporal flame-flicker assist for small/webcam fires.",
    )
    parser.add_argument(
        "--show-all",
        action="store_true",
        help="Show non-threat bounding boxes (e.g., person, cell phone) in the HUD.",
    )
    parser.add_argument(
        "--no-sound",
        action="store_true",
        help="Mute local system alert chime when threats are detected on live webcam.",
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
        enable_unhealthy_person=False if args.no_unhealthy else config.ENABLE_UNHEALTHY_PERSON_DETECTION,
        enable_flame_assist=not args.no_flame_assist,
        show_non_threat_boxes=args.show_all or config.SHOW_NON_THREAT_BOXES,
        enable_alert_sound=False if args.no_sound else config.ENABLE_ALERT_SOUND,
    )
    engine.run_live(source=source)


if __name__ == "__main__":
    main()
