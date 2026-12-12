"""
train_threat_model.py
Advanced Apple Silicon (MPS) / CUDA custom training & hard-negative mining pipeline
for the Automated Public-Space Threat Detection & Response System.

Capabilities:
  1. --init-dataset      Scaffold a 9-class YOLO dataset folder + dataset.yaml.
  2. --collect-negatives Capture webcam hard-negative frames (eyeglasses, phones,
                         pens, empty scenes) with empty labels to eliminate false alarms.
  3. --train             Run 2-stage transfer learning (backbone warmup -> full fine-tune)
                         with security-CCTV augmentations, cosine LR, AdamW, validation
                         metrics reporting, and automatic deployment to models/best.pt.
"""

from __future__ import annotations

import argparse
import logging
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
from ultralytics import YOLO

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_threat_model")

DEFAULT_DATASET_DIR: Path = config.BASE_DIR / "datasets" / "public_space_threats"
IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def scaffold_dataset(dataset_dir: Path) -> Path:
    """Create a complete 9-class YOLO dataset directory tree and dataset.yaml."""
    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    yaml_path = dataset_dir / "dataset.yaml"
    names_block = "\n".join(
        f"  {idx}: {cls_name}" for idx, cls_name in enumerate(config.THREAT_CLASSES)
    )
    yaml_content = (
        f"# Automated Public-Space Threat Detection Dataset (9 Canonical Classes)\n"
        f"path: {dataset_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"\n"
        f"names:\n"
        f"{names_block}\n"
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")
    logger.info("Dataset template ready at: %s", yaml_path)
    return yaml_path


def inspect_dataset(dataset_dir: Path) -> dict[str, int]:
    """Validate image/label pairing, positive annotations, and hard-negative counts."""
    stats = {
        "train_images": 0,
        "val_images": 0,
        "positive_labels": 0,
        "hard_negatives": 0,
        "missing_labels": 0,
    }
    class_counts: dict[int, int] = {i: 0 for i in range(len(config.THREAT_CLASSES))}

    for split in ("train", "val"):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        if not img_dir.is_dir():
            continue

        images = [p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
        stats[f"{split}_images"] = len(images)

        for img_path in images:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                stats["missing_labels"] += 1
                continue
            raw_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not raw_lines:
                stats["hard_negatives"] += 1
            else:
                stats["positive_labels"] += 1
                for line in raw_lines:
                    parts = line.split()
                    if parts and parts[0].isdigit():
                        cid = int(parts[0])
                        if cid in class_counts:
                            class_counts[cid] += 1

    logger.info(
        "Dataset audit | train=%d | val=%d | positive_imgs=%d | hard_negatives=%d | missing_labels=%d",
        stats["train_images"],
        stats["val_images"],
        stats["positive_labels"],
        stats["hard_negatives"],
        stats["missing_labels"],
    )
    for idx, cls_name in enumerate(config.THREAT_CLASSES):
        logger.info("  Class [%d] %-16s : %d boxes", idx, cls_name, class_counts[idx])

    return stats


def collect_hard_negatives(
    dataset_dir: Path,
    count: int = 40,
    interval_sec: float = 0.45,
    camera_source: int | str = config.CAMERA_SOURCE,
) -> int:
    """
    Capture background / distractor webcam frames (e.g. holding eyeglasses,
    sunglasses, phones, pens, hands) with empty .txt label files so the trained
    YOLO model learns NEVER to fire false alarms on everyday objects.
    """
    scaffold_dataset(dataset_dir)
    train_img_dir = dataset_dir / "images" / "train"
    train_lbl_dir = dataset_dir / "labels" / "train"

    if isinstance(camera_source, int) and platform.system() == "Darwin":
        cap = cv2.VideoCapture(camera_source, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(camera_source)

    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open camera '{camera_source}'. Check macOS Camera privacy permissions."
        )

    logger.info(
        "Capturing %d hard-negative frames. Hold up eyeglasses, phones, pens, and empty angles. Press 'q' to stop.",
        count,
    )
    saved = 0
    last_capture = 0.0
    stamp_prefix = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    try:
        while saved < count:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            now = time.monotonic()
            if now - last_capture >= interval_sec:
                stem = f"hardneg_{stamp_prefix}_{saved:04d}"
                cv2.imwrite(str(train_img_dir / f"{stem}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                # Empty label file explicitly teaches YOLO: 0 threats in this frame
                (train_lbl_dir / f"{stem}.txt").write_text("", encoding="utf-8")
                saved += 1
                last_capture = now

            preview = frame.copy()
            cv2.rectangle(preview, (0, 0), (preview.shape[1], 48), (15, 23, 42), -1)
            cv2.putText(
                preview,
                f"HARD-NEGATIVE CAPTURE: {saved}/{count} (Hold glasses/phone/normal scenes) | [Q] Stop",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (125, 211, 252),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("Hard-Negative Distractor Capture", preview)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    logger.info("Saved %d hard-negative training samples to %s", saved, train_img_dir)
    return saved


def train_advanced_model(
    data_yaml: Path,
    base_model: str = "yolo11m.pt",
    epochs: int = 80,
    freeze_epochs: int = 10,
    imgsz: int = 640,
    batch: int = 8,
    project_dir: Path | None = None,
) -> Path:
    """
    Execute an advanced 2-stage transfer-learning workflow optimized for macOS
    Apple Silicon (MPS) and NVIDIA CUDA, then deploy best.pt into models/best.pt.
    """
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found at '{data_yaml}'. Run '--init-dataset' first "
            "or pass '--data /path/to/dataset.yaml'."
        )

    dataset_dir = data_yaml.parent
    stats = inspect_dataset(dataset_dir)
    if stats["train_images"] == 0 or stats["val_images"] == 0:
        raise RuntimeError(
            f"Training requires labeled images in both '{dataset_dir}/images/train' "
            f"and '{dataset_dir}/images/val'. Add your annotated weapon/fire/medical dataset "
            "first (e.g. Roboflow YOLO format) before running --train."
        )

    device = config.get_compute_device()
    out_project = project_dir or (config.BASE_DIR / "runs" / "threat_training")
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # MPS stability settings: disable AMP float16 on Apple Silicon to prevent NaN box loss,
    # and keep dataloader workers conservative to avoid macOS spawn bottlenecks.
    use_amp = device == "cuda"
    workers = 4 if device == "cuda" else 0
    effective_batch = batch if device != "cpu" else min(batch, 4)

    logger.info(
        "Starting advanced training | Base='%s' | Device='%s' | Epochs=%d (warmup=%d) | ImgSz=%d | Batch=%d",
        base_model,
        device.upper(),
        epochs,
        freeze_epochs,
        imgsz,
        effective_batch,
    )

    stage1_weights: str = base_model

    # Stage 1: Frozen backbone head warm-up for stable convergence on new threat classes
    if freeze_epochs > 0 and freeze_epochs < epochs:
        logger.info("Stage 1/2: Warming up detection head with frozen backbone (%d epochs)...", freeze_epochs)
        warmup_model = YOLO(base_model)
        warmup_results = warmup_model.train(
            data=str(data_yaml),
            epochs=freeze_epochs,
            imgsz=imgsz,
            batch=effective_batch,
            device=device,
            workers=workers,
            amp=use_amp,
            freeze=10,
            optimizer="AdamW",
            lr0=0.002,
            lrf=0.1,
            cos_lr=True,
            project=str(out_project),
            name=f"stage1_warmup_{run_stamp}",
            exist_ok=True,
            verbose=True,
        )
        candidate_stage1 = Path(warmup_results.save_dir) / "weights" / "best.pt"
        if candidate_stage1.is_file():
            stage1_weights = str(candidate_stage1)

    # Stage 2: Full-network fine-tuning with security-CCTV lighting & scale augmentations
    remaining_epochs = max(1, epochs - (freeze_epochs if stage1_weights != base_model else 0))
    logger.info(
        "Stage 2/2: Full fine-tuning from '%s' for %d epochs with CCTV augmentations...",
        stage1_weights,
        remaining_epochs,
    )
    model = YOLO(stage1_weights)
    results = model.train(
        data=str(data_yaml),
        epochs=remaining_epochs,
        imgsz=imgsz,
        batch=effective_batch,
        device=device,
        workers=workers,
        amp=use_amp,
        optimizer="AdamW",
        lr0=0.0008,
        lrf=0.01,
        weight_decay=0.0005,
        cos_lr=True,
        patience=20,
        close_mosaic=min(10, max(1, remaining_epochs // 4)),
        # Security-CCTV & small-weapon data augmentations
        hsv_h=0.02,
        hsv_s=0.60,
        hsv_v=0.45,
        degrees=12.0,
        translate=0.12,
        scale=0.55,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.15,
        project=str(out_project),
        name=f"stage2_finetune_{run_stamp}",
        exist_ok=True,
        verbose=True,
    )

    best_trained = Path(results.save_dir) / "weights" / "best.pt"
    if not best_trained.is_file():
        raise FileNotFoundError(f"Training completed but best.pt was not found at {best_trained}")

    # Evaluate final checkpoint and report key accuracy metrics
    logger.info("Running final validation benchmark on %s...", best_trained)
    val_model = YOLO(str(best_trained))
    metrics = val_model.val(data=str(data_yaml), imgsz=imgsz, device=device, workers=workers)
    logger.info(
        "Validation Summary | mAP@50=%.4f | mAP@50-95=%.4f | Precision=%.4f | Recall=%.4f",
        float(metrics.box.map50),
        float(metrics.box.map),
        float(metrics.box.mp),
        float(metrics.box.mr),
    )

    # Deploy directly to models/best.pt so detector_engine.py activates it automatically
    config.ensure_directories()
    if config.CUSTOM_MODEL_PATH.is_file():
        backup_path = config.MODELS_DIR / f"best_backup_{run_stamp}.pt"
        shutil.copy2(config.CUSTOM_MODEL_PATH, backup_path)
        logger.info("Backed up previous custom model to %s", backup_path)

    shutil.copy2(best_trained, config.CUSTOM_MODEL_PATH)
    logger.info(
        "SUCCESS! Deployed trained model to '%s'. Run 'python detector_engine.py' to use it immediately.",
        config.CUSTOM_MODEL_PATH,
    )
    return config.CUSTOM_MODEL_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Advanced Threat Model Trainer & Hard-Negative Collector (MPS / CUDA)"
    )
    parser.add_argument(
        "--init-dataset",
        action="store_true",
        help="Scaffold the 9-class YOLO dataset folder structure and dataset.yaml.",
    )
    parser.add_argument(
        "--collect-negatives",
        action="store_true",
        help="Capture hard-negative distractor webcam frames (eyeglasses, phones, pens) to stop false alarms.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=40,
        help="Number of hard-negative frames to capture with --collect-negatives.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run 2-stage transfer learning and deploy the resulting checkpoint to models/best.pt.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATASET_DIR / "dataset.yaml",
        help="Path to YOLO dataset.yaml file.",
    )
    parser.add_argument(
        "--base-model",
        default="yolo11m.pt",
        help="Pretrained base weights for transfer learning (e.g. yolo11m.pt, yolo26m.pt, yolov8m.pt).",
    )
    parser.add_argument("--epochs", type=int, default=80, help="Total training epochs.")
    parser.add_argument(
        "--freeze-epochs",
        type=int,
        default=10,
        help="Stage 1 frozen-backbone warm-up epochs (set 0 to skip stage 1).",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Training image resolution (640 or 960).")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (8 is safe on 16GB Apple Silicon).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = args.data.parent

    if args.init_dataset:
        scaffold_dataset(dataset_dir)
        inspect_dataset(dataset_dir)
        return

    if args.collect_negatives:
        collect_hard_negatives(dataset_dir=dataset_dir, count=args.count)
        return

    if args.train:
        train_advanced_model(
            data_yaml=args.data,
            base_model=args.base_model,
            epochs=args.epochs,
            freeze_epochs=args.freeze_epochs,
            imgsz=args.imgsz,
            batch=args.batch,
        )
        return

    logger.info("No action flag provided. Run with --init-dataset, --collect-negatives, or --train.")


if __name__ == "__main__":
    main()
