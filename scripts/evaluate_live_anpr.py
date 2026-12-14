#!/usr/bin/env python3
"""Evaluate the trained plate detector on a YOLO detection split."""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from app.models.plate_detector import PlateDetector


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_yolo_label_file(label_path, image_width, image_height):
    boxes = []
    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        values = line.split()
        if not values:
            continue
        if len(values) != 5:
            raise ValueError(
                f"{label_path}:{line_number}: expected class_id x_center "
                "y_center width height."
            )
        try:
            class_id = int(values[0])
            x_center, y_center, width, height = (
                float(value) for value in values[1:]
            )
        except ValueError as error:
            raise ValueError(
                f"{label_path}:{line_number}: invalid YOLO annotation."
            ) from error

        coordinates = (x_center, y_center, width, height)
        if (
            class_id < 0
            or not all(math.isfinite(value) for value in coordinates)
            or not all(0.0 <= value <= 1.0 for value in coordinates)
            or width <= 0.0
            or height <= 0.0
        ):
            raise ValueError(
                f"{label_path}:{line_number}: annotation values are out of range."
            )

        x1 = max(0.0, (x_center - width / 2.0) * image_width)
        y1 = max(0.0, (y_center - height / 2.0) * image_height)
        x2 = min(float(image_width), (x_center + width / 2.0) * image_width)
        y2 = min(float(image_height), (y_center + height / 2.0) * image_height)
        boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return boxes


def box_iou(first, second):
    intersection_width = max(
        0.0,
        min(first["x2"], second["x2"]) - max(first["x1"], second["x1"]),
    )
    intersection_height = max(
        0.0,
        min(first["y2"], second["y2"]) - max(first["y1"], second["y1"]),
    )
    intersection = intersection_width * intersection_height
    first_area = max(0.0, first["x2"] - first["x1"]) * max(
        0.0,
        first["y2"] - first["y1"],
    )
    second_area = max(0.0, second["x2"] - second["x1"]) * max(
        0.0,
        second["y2"] - second["y1"],
    )
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def match_detections(ground_truth, predictions, iou_threshold):
    ordered_predictions = sorted(
        predictions,
        key=lambda prediction: float(prediction.get("confidence", 0.0)),
        reverse=True,
    )
    matched_ground_truth = set()
    true_positives = 0
    false_positives = 0

    for prediction in ordered_predictions:
        best_index = None
        best_iou = 0.0
        for index, truth in enumerate(ground_truth):
            if index in matched_ground_truth:
                continue
            overlap = box_iou(truth, prediction["bbox"])
            if overlap > best_iou:
                best_index = index
                best_iou = overlap

        if best_index is not None and best_iou >= iou_threshold:
            matched_ground_truth.add(best_index)
            true_positives += 1
        else:
            false_positives += 1

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": len(ground_truth) - true_positives,
    }


def _metric(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def resize_for_live_input(image, max_width=None, max_height=None):
    if max_width is None and max_height is None:
        return image, 1.0, 1.0
    if max_width is None or max_height is None:
        raise ValueError("Both maximum input dimensions must be provided.")

    height, width = image.shape[:2]
    scale = min(1.0, max_width / width, max_height / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    if (resized_width, resized_height) == (width, height):
        return image, 1.0, 1.0

    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )
    return (
        resized,
        resized_width / width,
        resized_height / height,
    )


def evaluate_split(
    dataset_root,
    split,
    model_path,
    iou_match_threshold=0.5,
    confidence_threshold=None,
    max_width=None,
    max_height=None,
    image_size=None,
):
    images_dir = dataset_root / "images" / split
    labels_dir = dataset_root / "labels" / split
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Expected both {images_dir} and {labels_dir}."
        )

    image_paths = sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise ValueError(f"No images found in {images_dir}.")

    detector_options = {"model_path": model_path}
    if confidence_threshold is not None:
        detector_options["confidence_threshold"] = confidence_threshold
    detector = PlateDetector(**detector_options)
    totals = {
        "true_positives": 0,
        "false_positives": 0,
        "false_negatives": 0,
    }
    latencies_ms = []
    resize_latencies_ms = []
    missing_label_count = 0

    for image_path in image_paths:
        relative_path = image_path.relative_to(images_dir)
        label_path = (labels_dir / relative_path).with_suffix(".txt")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to decode image: {image_path}")
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing annotation: {label_path}")

        height, width = image.shape[:2]
        ground_truth = parse_yolo_label_file(
            label_path,
            width,
            height,
        )
        resize_started = time.perf_counter()
        inference_image, scale_x, scale_y = resize_for_live_input(
            image,
            max_width,
            max_height,
        )
        resize_latencies_ms.append(
            (time.perf_counter() - resize_started) * 1000.0
        )
        started = time.perf_counter()
        if confidence_threshold is None and image_size is None:
            predictions = detector.detect(inference_image)
        else:
            predictions = detector.detect(
                inference_image,
                confidence_threshold=confidence_threshold,
                image_size=image_size,
            )
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        if scale_x != 1.0 or scale_y != 1.0:
            predictions = [
                {
                    **prediction,
                    "bbox": {
                        "x1": prediction["bbox"]["x1"] / scale_x,
                        "y1": prediction["bbox"]["y1"] / scale_y,
                        "x2": prediction["bbox"]["x2"] / scale_x,
                        "y2": prediction["bbox"]["y2"] / scale_y,
                    },
                }
                for prediction in predictions
            ]
        counts = match_detections(
            ground_truth,
            predictions,
            iou_match_threshold,
        )
        for key in totals:
            totals[key] += counts[key]
        if not ground_truth:
            missing_label_count += 1

    precision = _metric(
        totals["true_positives"],
        totals["true_positives"] + totals["false_positives"],
    )
    recall = _metric(
        totals["true_positives"],
        totals["true_positives"] + totals["false_negatives"],
    )
    f1 = _metric(2.0 * precision * recall, precision + recall)
    total_inference_seconds = sum(latencies_ms) / 1000.0

    return {
        "dataset_root": str(dataset_root),
        "split": split,
        "model": str(model_path),
        "detector_confidence_threshold": detector.confidence_threshold,
        "detector_image_size": image_size or 640,
        "live_input_max_dimensions": (
            {"width": max_width, "height": max_height}
            if max_width is not None
            else None
        ),
        "images_evaluated": len(image_paths),
        "images_without_ground_truth_boxes": missing_label_count,
        "ground_truth_boxes": (
            totals["true_positives"] + totals["false_negatives"]
        ),
        "true_positives": totals["true_positives"],
        "false_positives": totals["false_positives"],
        "false_negatives": totals["false_negatives"],
        "match_iou_threshold": iou_match_threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "inference_latency_ms": {
            "mean": statistics.mean(latencies_ms),
            "median": statistics.median(latencies_ms),
            "p95": sorted(latencies_ms)[
                min(len(latencies_ms) - 1, math.ceil(len(latencies_ms) * 0.95) - 1)
            ],
        },
        "resize_latency_ms_mean": statistics.mean(resize_latencies_ms),
        "inference_fps": (
            len(latencies_ms) / total_inference_seconds
            if total_inference_seconds
            else 0.0
        ),
        "metric_scope": (
            "Plate bounding-box detection only; OCR correctness is not "
            "measured because YOLO labels do not contain registration text."
        ),
    }


def select_ground_truth_crops(dataset_root, split, sample_count):
    images_dir = dataset_root / "images" / split
    labels_dir = dataset_root / "labels" / split
    samples = []
    for image_path in sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to decode image: {image_path}")
        height, width = image.shape[:2]
        label_path = (
            labels_dir / image_path.relative_to(images_dir)
        ).with_suffix(".txt")
        boxes = parse_yolo_label_file(label_path, width, height)
        for box in boxes:
            x1 = max(0, math.floor(box["x1"]))
            y1 = max(0, math.floor(box["y1"]))
            x2 = min(width, math.ceil(box["x2"]))
            y2 = min(height, math.ceil(box["y2"]))
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                raise ValueError(f"Ground-truth crop is empty: {image_path}")
            samples.append({
                "image": image_path.name,
                "bbox": box,
                "crop": crop,
                "width": x2 - x1,
            })

    if not samples:
        raise ValueError(f"No ground-truth plate crops found in {split}.")

    samples.sort(key=lambda sample: (sample["width"], sample["image"]))
    count = min(sample_count, len(samples))
    if count == len(samples):
        return samples
    indices = [
        round(index * (len(samples) - 1) / max(1, count - 1))
        for index in range(count)
    ]
    return [samples[index] for index in indices]


def evaluate_ocr_candidates(dataset_root, split, sample_count):
    from app.services.plate_enhancement_service import (
        PlateEnhancementService,
    )
    from app.services.plate_recognition_service import (
        PlateRecognitionService,
    )

    samples = select_ground_truth_crops(
        dataset_root,
        split,
        sample_count,
    )
    enhancement_service = PlateEnhancementService()
    recognition_service = PlateRecognitionService()
    original_latencies = []
    enhanced_latencies = []
    agreements = 0
    original_statuses = {}
    enhanced_statuses = {}
    selected_variants = {}

    for sample in samples:
        original_started = time.perf_counter()
        original_result = recognition_service.recognize_plate(
            sample["crop"]
        )
        original_latencies.append(
            (time.perf_counter() - original_started) * 1000.0
        )

        enhanced_images = enhancement_service.enhance(sample["crop"])
        enhanced_candidates = {
            "original": sample["crop"],
            **enhanced_images,
        }
        enhanced_started = time.perf_counter()
        enhanced_result = recognition_service.recognize_plate(
            enhanced_candidates
        )
        enhanced_latencies.append(
            (time.perf_counter() - enhanced_started) * 1000.0
        )

        same_text = (
            original_result["recognized_text"]
            == enhanced_result["recognized_text"]
        )
        agreements += int(same_text)
        original_status = original_result["status"]
        enhanced_status = enhanced_result["status"]
        original_statuses[original_status] = (
            original_statuses.get(original_status, 0) + 1
        )
        enhanced_statuses[enhanced_status] = (
            enhanced_statuses.get(enhanced_status, 0) + 1
        )
        variant = enhanced_result.get("selected_variant") or "unknown"
        selected_variants[variant] = selected_variants.get(variant, 0) + 1

    return {
        "split": split,
        "samples": len(samples),
        "sample_images": [sample["image"] for sample in samples],
        "crop_source": "ground-truth YOLO plate bounding boxes",
        "original": {
            "mean_latency_ms": statistics.mean(original_latencies),
            "median_latency_ms": statistics.median(original_latencies),
            "validation_status_counts": original_statuses,
        },
        "enhanced_candidates": {
            "mean_latency_ms": statistics.mean(enhanced_latencies),
            "median_latency_ms": statistics.median(enhanced_latencies),
            "validation_status_counts": enhanced_statuses,
            "selected_variant_counts": selected_variants,
        },
        "same_normalized_text_count": agreements,
        "same_normalized_text_fraction": agreements / len(samples),
        "exact_match_accuracy": None,
        "character_accuracy": None,
        "accuracy_note": (
            "No exact registration-text annotations are present; OCR "
            "correctness cannot be measured from bounding-box labels."
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Measure plate detector precision/recall on a labeled val or "
            "held-out test split. Training data is intentionally unsupported."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "anpr_yolo_dataset_clean",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "models" / "plate" / "plate.pt",
    )
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument(
        "--match-iou",
        type=float,
        default=0.5,
        help="Ground-truth matching IoU; this is not the detector NMS IoU.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        help=(
            "Optional detector confidence for validation-only experiments. "
            "Omit to use the current PlateDetector default."
        ),
    )
    parser.add_argument("--max-width", type=int)
    parser.add_argument("--max-height", type=int)
    parser.add_argument(
        "--imgsz",
        type=int,
        help="Optional Ultralytics inference image size for validation experiments.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output path; no files are written by default.",
    )
    parser.add_argument(
        "--compare-ocr-candidates",
        action="store_true",
        help=(
            "Compare original ground-truth plate crops with the existing "
            "enhancement candidate set. Requires local TrOCR weights."
        ),
    )
    parser.add_argument(
        "--ocr-samples",
        type=int,
        default=16,
        help="Number of deterministic width-stratified crops for OCR comparison.",
    )
    arguments = parser.parse_args()

    if not 0.0 < arguments.match_iou <= 1.0:
        parser.error("--match-iou must be in (0, 1].")
    if (
        arguments.confidence is not None
        and not 0.0 <= arguments.confidence <= 1.0
    ):
        parser.error("--confidence must be in [0, 1].")
    if (
        (arguments.max_width is None) != (arguments.max_height is None)
        or (
            arguments.max_width is not None
            and (arguments.max_width <= 0 or arguments.max_height <= 0)
        )
    ):
        parser.error(
            "--max-width and --max-height must be provided together "
            "as positive values."
        )
    if arguments.imgsz is not None and arguments.imgsz <= 0:
        parser.error("--imgsz must be positive.")
    if arguments.ocr_samples <= 0:
        parser.error("--ocr-samples must be positive.")
    if not arguments.model.is_file():
        parser.error(f"Model weights not found: {arguments.model}")

    report = evaluate_split(
        arguments.dataset_root.resolve(),
        arguments.split,
        arguments.model.resolve(),
        arguments.match_iou,
        arguments.confidence,
        arguments.max_width,
        arguments.max_height,
        arguments.imgsz,
    )
    if arguments.compare_ocr_candidates:
        report["ocr_candidate_comparison"] = evaluate_ocr_candidates(
            arguments.dataset_root.resolve(),
            arguments.split,
            arguments.ocr_samples,
        )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
