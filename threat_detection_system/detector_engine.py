"""
detector_engine.py
Real-time OpenCV + Ultralytics YOLO / SAHI threat detection engine.
Supports Apple Silicon MPS acceleration, temporal persistence filtering,
per-class cooldown timers, tactical HUD rendering, and batch video analysis.
"""

from __future__ import annotations

import argparse
import logging
import platform
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from ultralytics import YOLO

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
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    department: str
    is_threat: bool


class TemporalPersistenceFilter:
    """
    Requires a threat class to appear in N consecutive frames before firing.
    Prevents single-frame false positives from triggering emergency dispatch.
    """

    def __init__(self, required_frames: int = config.PERSISTENCE_FRAMES) -> None:
        self.required_frames = max(1, int(required_frames))
        self._streaks: Dict[str, int] = {}

    def update(self, detected_threats: Dict[str, float]) -> Dict[str, int]:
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
        self._last_alert_time: Dict[str, float] = {}

    def can_alert(self, label: str, now: Optional[float] = None) -> bool:
        current = time.monotonic() if now is None else now
        last_time = self._last_alert_time.get(label)
        if last_time is None:
            return True
        return (current - last_time) >= self.cooldown_seconds

    def record_alert(self, label: str, now: Optional[float] = None) -> None:
        self._last_alert_time[label] = time.monotonic() if now is None else now

    def remaining_seconds(self, label: str, now: Optional[float] = None) -> float:
        current = time.monotonic() if now is None else now
        last_time = self._last_alert_time.get(label)
        if last_time is None:
            return 0.0
        return max(0.0, self.cooldown_seconds - (current - last_time))

    def reset(self) -> None:
        self._last_alert_time.clear()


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
        dry_run_alerts: bool = config.DRY_RUN_ALERTS,
        model_path_override: Optional[str] = None,
        dispatcher: Optional[AlertDispatcher] = None,
    ) -> None:
        config.ensure_directories()

        self.camera_zone = camera_zone
        self.confidence_threshold = float(confidence_threshold)
        self.use_sahi = bool(use_sahi)
        self.device = config.get_compute_device()
        self.dispatcher = dispatcher or AlertDispatcher(dry_run=dry_run_alerts)
        self.persistence = TemporalPersistenceFilter(required_frames=persistence_frames)
        self.cooldown = PerClassCooldownTimer(cooldown_seconds=cooldown_seconds)

        if model_path_override:
            self.model_path = model_path_override
            self.is_custom_model = Path(model_path_override).is_file()
        else:
            self.model_path, self.is_custom_model = config.resolve_model_path()

        self.yolo_model: Optional[YOLO] = None
        self.sahi_model = None
        self._active_banner_text: str = ""
        self._active_banner_color: Tuple[int, int, int] = (45, 45, 235)
        self._banner_expiry: float = 0.0

        self._load_models()

    def _load_models(self) -> None:
        """Load Ultralytics YOLO model and lazily prepare SAHI wrapper if requested."""
        source_kind = "custom model" if self.is_custom_model else "fallback pretrained model"
        logger.info("Loading %s '%s' on device '%s'...", source_kind, self.model_path, self.device)
        try:
            self.yolo_model = YOLO(self.model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load YOLO model '{self.model_path}'. "
                f"Ensure the weights exist locally or an internet connection is available "
                f"for automatic download. Original error: {exc}"
            ) from exc

        if self.use_sahi:
            self._init_sahi_model()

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

    def _predict_standard_yolo(self, frame: np.ndarray) -> List[Detection]:
        assert self.yolo_model is not None
        try:
            results = self.yolo_model.predict(
                source=frame,
                conf=self.confidence_threshold,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            if self.device == "mps":
                logger.warning("MPS inference error (%s); retrying on CPU.", exc)
                self.device = "cpu"
                results = self.yolo_model.predict(
                    source=frame,
                    conf=self.confidence_threshold,
                    device="cpu",
                    verbose=False,
                )
            else:
                raise

        detections: List[Detection] = []
        if not results:
            return detections

        result = results[0]
        names = result.names or {}
        if result.boxes is None:
            return detections

        for box in result.boxes:
            cls_idx = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            raw_label = str(names.get(cls_idx, f"class_{cls_idx}"))
            normalized = normalize_threat_label(raw_label)
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            threat = is_monitored_threat(normalized)
            dept = resolve_department(normalized) if threat else config.DEFAULT_DEPARTMENT
            detections.append(
                Detection(
                    label=normalized,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    department=dept,
                    is_threat=threat,
                )
            )
        return detections

    def _predict_sahi(self, frame: np.ndarray) -> List[Detection]:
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

        detections: List[Detection] = []
        for obj in sahi_result.object_prediction_list:
            conf = float(obj.score.value)
            if conf < self.confidence_threshold:
                continue
            normalized = normalize_threat_label(str(obj.category.name))
            x1, y1, x2, y2 = [int(round(v)) for v in obj.bbox.to_xyxy()]
            threat = is_monitored_threat(normalized)
            dept = resolve_department(normalized) if threat else config.DEFAULT_DEPARTMENT
            detections.append(
                Detection(
                    label=normalized,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    department=dept,
                    is_threat=threat,
                )
            )
        return detections

    def detect_frame(self, frame: np.ndarray) -> List[Detection]:
        """Run either SAHI sliced inference or standard YOLO inference on one BGR frame."""
        if self.use_sahi:
            return self._predict_sahi(frame)
        return self._predict_standard_yolo(frame)

    def draw_tactical_hud(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        fps: float,
        now_monotonic: Optional[float] = None,
    ) -> np.ndarray:
        """Render clean tactical bounding boxes, telemetry header, and alert status banner."""
        annotated = frame.copy()
        height, width = annotated.shape[:2]
        now = time.monotonic() if now_monotonic is None else now_monotonic

        # 1. Draw bounding boxes for monitored threats (and subtle markers for non-threats)
        for det in detections:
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
            else "STATUS: MONITORING NOMINAL  |  KEYS: [S] Toggle SAHI  [Q] Quit"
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
    ) -> Tuple[np.ndarray, List[Detection], List[IncidentRecord]]:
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
        frame_threats: Dict[str, float] = {}
        for det in detections:
            if det.is_threat:
                prev = frame_threats.get(det.label, 0.0)
                if det.confidence > prev:
                    frame_threats[det.label] = det.confidence

        self.persistence.update(frame_threats)
        annotated = self.draw_tactical_hud(frame, detections, fps=fps, now_monotonic=now)

        dispatched_records: List[IncidentRecord] = []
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

    def _open_capture(self, source: Union[int, str]) -> cv2.VideoCapture:
        """Open webcam or video stream cleanly, using AVFoundation on macOS webcams."""
        if isinstance(source, int) and platform.system() == "Darwin":
            cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(source)

    def run_live(self, source: Union[int, str] = config.CAMERA_SOURCE) -> None:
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
        frame_times: Deque[float] = deque(maxlen=30)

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
        except KeyboardInterrupt:
            logger.info("Interrupted via Ctrl+C. Shutting down cleanly.")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            # macOS HighGUI needs a brief waitKey pump to close windows immediately
            cv2.waitKey(1)

    def process_video_file(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        progress_callback: Optional[Callable[[int, int], None]] = None,
        frame_stride: int = 1,
    ) -> Dict[str, object]:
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
        triggered_alerts: List[IncidentRecord] = []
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
        "--live-alerts",
        "--live-telegram",
        dest="live_alerts",
        action="store_true",
        help="Disable dry-run mode and send live Gmail SMTP & Telegram security alerts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source: Union[int, str] = int(args.source) if args.source.isdigit() else args.source
    dry_run = False if args.live_alerts else config.DRY_RUN_ALERTS

    engine = ThreatDetectorEngine(
        camera_zone=args.zone,
        confidence_threshold=args.conf,
        persistence_frames=args.persistence,
        cooldown_seconds=args.cooldown,
        use_sahi=args.sahi,
        dry_run_alerts=dry_run,
    )
    engine.run_live(source=source)


if __name__ == "__main__":
    main()
