#!/usr/bin/env python3
"""Evaluate the complete Live Camera frame pipeline on YOLO-labeled images."""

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

from app.pipeline.anpr_pipeline import (
    ANPRPipeline,
    LIVE_PLATE_DUPLICATE_IOU_THRESHOLD,
)
from scripts.evaluate_live_anpr import (
    IMAGE_SUFFIXES,
    box_iou,
    parse_yolo_label_file,
)


def _match_counts(ground_truth, predictions, threshold):
    remaining = set(range(len(ground_truth)))
    true_positives = 0
    false_positives = 0
    for prediction in sorted(
        predictions,
        key=lambda item: float(item.get("confidence", 0.0)),
        reverse=True,
    ):
        best_index = None
        best_overlap = 0.0
        for index in remaining:
            overlap = box_iou(ground_truth[index], prediction["bbox"])
            if overlap > best_overlap:
                best_index = index
                best_overlap = overlap
        if best_index is not None and best_overlap >= threshold:
            remaining.remove(best_index)
            true_positives += 1
        else:
            false_positives += 1
    return true_positives, false_positives, len(remaining)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def deduplicate_plate_detections(plates, iou_threshold):
    ordered = sorted(
        plates,
        key=lambda item: float(item.get("confidence", 0.0)),
        reverse=True,
    )
    kept = []
    for plate in ordered:
        if all(
            box_iou(plate["bbox"], accepted["bbox"]) <= iou_threshold
            for accepted in kept
        ):
            kept.append(plate)
    return kept


def evaluate_pipeline(
    dataset_root,
    split,
    confidence_threshold,
    input_width=640,
    input_height=480,
    jpeg_quality=78,
    match_iou=0.5,
    image_size=None,
    deduplicate_iou=None,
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

    pipeline = ANPRPipeline()
    totals = {"tp": 0, "fp": 0, "fn": 0}
    stage_totals = {}
    frame_latencies_ms = []
    camera_preprocess_latencies_ms = []
    vehicles_detected = 0
    plates_detected = 0
    started_all = time.perf_counter()

    for image_path in image_paths:
        relative_path = image_path.relative_to(images_dir)
        label_path = (labels_dir / relative_path).with_suffix(".txt")
        source = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if source is None:
            raise ValueError(f"Unable to decode image: {image_path}")
        source_height, source_width = source.shape[:2]
        source_ground_truth = parse_yolo_label_file(
            label_path,
            source_width,
            source_height,
        )

        preprocess_started = time.perf_counter()
        scale = min(
            1.0,
            input_width / source_width,
            input_height / source_height,
        )
        output_width = max(1, round(source_width * scale))
        output_height = max(1, round(source_height * scale))
        resized = cv2.resize(
            source,
            (output_width, output_height),
            interpolation=(
                cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            ),
        ) if scale < 1.0 else source
        encoded, jpeg = cv2.imencode(
            ".jpg",
            resized,
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
        )
        if not encoded:
            raise RuntimeError(f"Unable to JPEG encode {image_path}.")
        frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Unable to JPEG decode {image_path}.")
        camera_preprocess_latencies_ms.append(
            (time.perf_counter() - preprocess_started) * 1000.0
        )

        scale_x = output_width / source_width
        scale_y = output_height / source_height
        ground_truth = [
            {
                "x1": box["x1"] * scale_x,
                "y1": box["y1"] * scale_y,
                "x2": box["x2"] * scale_x,
                "y2": box["y2"] * scale_y,
            }
            for box in source_ground_truth
        ]

        timings = {}
        started = time.perf_counter()
        result, _annotated = pipeline.process_live_frame(
            frame,
            plate_confidence_threshold=confidence_threshold,
            plate_image_size=image_size,
            stage_timings=timings,
        )
        frame_latencies_ms.append(
            (time.perf_counter() - started) * 1000.0
        )
        for name, duration in timings.items():
            stage_totals[name] = stage_totals.get(name, 0.0) + duration

        predictions = []
        for vehicle in result["vehicles"]:
            vehicles_detected += 1
            predictions.extend(vehicle.get("license_plates", []))
        plates_detected += len(predictions)
        if deduplicate_iou is not None:
            predictions = deduplicate_plate_detections(
                predictions,
                deduplicate_iou,
            )
        tp, fp, fn = _match_counts(
            ground_truth,
            predictions,
            match_iou,
        )
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn

    elapsed_seconds = time.perf_counter() - started_all
    precision = _ratio(totals["tp"], totals["tp"] + totals["fp"])
    recall = _ratio(totals["tp"], totals["tp"] + totals["fn"])
    f1 = _ratio(2 * precision * recall, precision + recall)
    mean_latency = statistics.mean(frame_latencies_ms)
    return {
        "dataset_root": str(dataset_root),
        "split": split,
        "model": str(PROJECT_ROOT / "models" / "plate" / "plate.pt"),
        "images_evaluated": len(image_paths),
        "camera_input_simulation": {
            "max_width": input_width,
            "max_height": input_height,
            "jpeg_quality": jpeg_quality,
        },
        "plate_confidence_threshold": confidence_threshold,
        "plate_image_size": image_size or 640,
        "live_pipeline_deduplicate_iou": (
            LIVE_PLATE_DUPLICATE_IOU_THRESHOLD
        ),
        "additional_evaluation_deduplicate_iou": deduplicate_iou,
        "match_iou_threshold": match_iou,
        "vehicles_detected": vehicles_detected,
        "plate_detections": plates_detected,
        "ground_truth_boxes": totals["tp"] + totals["fn"],
        "true_positives": totals["tp"],
        "false_positives": totals["fp"],
        "false_negatives": totals["fn"],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pipeline_latency_ms": {
            "mean": mean_latency,
            "median": statistics.median(frame_latencies_ms),
            "p95": sorted(frame_latencies_ms)[
                min(
                    len(frame_latencies_ms) - 1,
                    math.ceil(len(frame_latencies_ms) * 0.95) - 1,
                )
            ],
        },
        "stage_latency_mean_ms_per_image": {
            name: duration / len(image_paths)
            for name, duration in sorted(stage_totals.items())
        },
        "camera_preprocessing_mean_ms": statistics.mean(
            camera_preprocess_latencies_ms
        ),
        "pipeline_fps": (
            len(image_paths) / sum(frame_latencies_ms) * 1000.0
            if sum(frame_latencies_ms)
            else 0.0
        ),
        "wall_fps": len(image_paths) / elapsed_seconds if elapsed_seconds else 0.0,
        "ocr_exact_match_accuracy": None,
        "ocr_metric_note": (
            "The dataset has bounding-box labels only; exact plate text is "
            "unavailable, so OCR correctness is not measured."
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the complete live frame path; train split is unsupported."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "anpr_yolo_dataset_clean",
    )
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Plate detector confidence; use val for selection, test for final comparison.",
    )
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--max-width", type=int, default=640)
    parser.add_argument("--max-height", type=int, default=480)
    parser.add_argument("--jpeg-quality", type=int, default=78)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--deduplicate-iou", type=float)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()

    if not 0.0 <= arguments.confidence <= 1.0:
        parser.error("--confidence must be in [0, 1].")
    if arguments.imgsz is not None and arguments.imgsz <= 0:
        parser.error("--imgsz must be positive.")
    if arguments.max_width <= 0 or arguments.max_height <= 0:
        parser.error("Input dimensions must be positive.")
    if not 1 <= arguments.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100.")
    if not 0.0 < arguments.match_iou <= 1.0:
        parser.error("--match-iou must be in (0, 1].")
    if (
        arguments.deduplicate_iou is not None
        and not 0.0 <= arguments.deduplicate_iou <= 1.0
    ):
        parser.error("--deduplicate-iou must be in [0, 1].")

    report = evaluate_pipeline(
        arguments.dataset_root.resolve(),
        arguments.split,
        arguments.confidence,
        arguments.max_width,
        arguments.max_height,
        arguments.jpeg_quality,
        arguments.match_iou,
        arguments.imgsz,
        arguments.deduplicate_iou,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
