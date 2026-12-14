
from pathlib import Path
import threading
from uuid import uuid4
import time

import cv2
import numpy as np
from PIL import Image

from app.services.inference_service import InferenceService


LIVE_PLATE_DUPLICATE_IOU_THRESHOLD = 0.5


class ANPRPipeline:
    """
    Main Automatic Number Plate Recognition pipeline.

    Processing workflow:

        Image Input
            |
        Vehicle Detection
            |
        Vehicle Cropping
            |
        License Plate Detection
            |
        Plate Quality Analysis
            |
        Plate Visibility Analysis
            |
        Image Enhancement
            |
        Multi-candidate OCR
            |
        OCR Validation
            |
        Image Annotation
            |
        Result Storage
    """

    def __init__(self):

        self.inference_service = InferenceService()
        self.inference_lock = threading.RLock()

        self.project_root = (
            Path(__file__).resolve().parents[2]
        )

        self.processed_dir = (
            self.project_root
            / "data"
            / "processed"
        )

        self.processed_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # ==================================================
    # IMAGE PROCESSING
    # ==================================================

    def process_image(self, image_path):

        start_time = time.perf_counter()

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Input image not found: {image_path}"
            )

        # --------------------------------------------------
        # 1. LOAD ORIGINAL IMAGE
        # --------------------------------------------------

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        width, height = image.size

        original_image = cv2.imread(
            str(image_path)
        )

        if original_image is None:
            raise ValueError(
                "Unable to read image with OpenCV."
            )

        with self.inference_lock:
            frame_result, annotated_image = self._process_frame(
                original_image,
                image,
                width=width,
                height=height,
            )

        result_id = uuid4().hex

        annotated_filename = (
            f"{result_id}.jpg"
        )

        annotated_path = (
            self.processed_dir
            / annotated_filename
        )

        save_success = cv2.imwrite(
            str(annotated_path),
            annotated_image
        )

        if not save_success:
            raise RuntimeError(
                "Failed to save annotated image."
            )

        processing_time = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "result_id": result_id,
            "success": frame_result["success"],
            "image": {
                "filename": image_path.name,
                "width": width,
                "height": height,
            },
            "files": {
                "annotated_image": (
                    f"/processed/{annotated_filename}"
                )
            },
            "summary": frame_result["summary"],
            "processing": {
                "time_ms": round(
                    processing_time,
                    2
                )
            },
            "vehicles": frame_result["vehicles"],
        }

    def process_frame(self, frame):
        """
        Process one OpenCV frame or PIL image without file I/O.

        OpenCV arrays are interpreted as grayscale, BGR, or BGRA images.
        Returns a JSON-compatible result and a separate annotated BGR frame.
        """

        start_time = time.perf_counter()

        original_image, vehicle_image = self._prepare_frame(frame)

        with self.inference_lock:
            result, annotated_image = self._process_frame(
                original_image,
                vehicle_image,
            )

        result["processing"] = {
            "time_ms": round(
                (time.perf_counter() - start_time) * 1000,
                2,
            )
        }

        return result, annotated_image

    def process_live_frame(
        self,
        frame,
        plate_confidence_threshold=0.60,
        plate_image_size=None,
        stage_timings=None,
    ):
        """Process a frame with live-only detector settings and optional timings."""

        start_time = time.perf_counter()
        original_image, vehicle_image = self._prepare_frame(frame)

        with self.inference_lock:
            result, annotated_image = self._process_frame(
                original_image,
                vehicle_image,
                plate_confidence_threshold=plate_confidence_threshold,
                plate_image_size=plate_image_size,
                stage_timings=stage_timings,
            )

        self._deduplicate_live_plates(result)
        result["processing"] = {
            "time_ms": round(
                (time.perf_counter() - start_time) * 1000,
                2,
            )
        }
        return result, annotated_image

    @staticmethod
    def _deduplicate_live_plates(
        result,
        iou_threshold=LIVE_PLATE_DUPLICATE_IOU_THRESHOLD,
    ):
        indexed_plates = []
        for vehicle_index, vehicle in enumerate(result["vehicles"]):
            for plate_index, plate in enumerate(vehicle["license_plates"]):
                indexed_plates.append((
                    vehicle_index,
                    plate_index,
                    plate,
                ))

        kept = []
        for candidate in sorted(
            indexed_plates,
            key=lambda item: float(item[2].get("confidence", 0.0)),
            reverse=True,
        ):
            candidate_box = candidate[2]["bbox"]
            duplicate = any(
                ANPRPipeline._box_iou(
                    candidate_box,
                    accepted[2]["bbox"],
                ) > iou_threshold
                for accepted in kept
            )
            if not duplicate:
                kept.append(candidate)

        kept_indices = {
            (vehicle_index, plate_index)
            for vehicle_index, plate_index, _plate in kept
        }
        for vehicle_index, vehicle in enumerate(result["vehicles"]):
            vehicle["license_plates"] = [
                plate
                for plate_index, plate
                in enumerate(vehicle["license_plates"])
                if (vehicle_index, plate_index) in kept_indices
            ]

        result["summary"]["plates_detected"] = len(kept)
        result["summary"]["ocr_results"] = sum(
            bool(plate.get("ocr", {}).get("recognized_text"))
            for _vehicle_index, _plate_index, plate in kept
        )
        result["summary"]["validated_plates"] = sum(
            plate.get("ocr", {}).get("status") == "accepted"
            for _vehicle_index, _plate_index, plate in kept
        )

    @staticmethod
    def _box_iou(first, second):
        intersection_width = max(
            0.0,
            min(first["x2"], second["x2"])
            - max(first["x1"], second["x1"]),
        )
        intersection_height = max(
            0.0,
            min(first["y2"], second["y2"])
            - max(first["y1"], second["y1"]),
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

    @staticmethod
    def _prepare_frame(frame):
        if isinstance(frame, Image.Image):
            vehicle_image = frame.convert("RGB")
            rgb_image = np.asarray(vehicle_image)
            original_image = cv2.cvtColor(
                rgb_image,
                cv2.COLOR_RGB2BGR,
            )
            return original_image, vehicle_image

        if not isinstance(frame, np.ndarray):
            raise TypeError(
                "Frame must be an OpenCV NumPy array or a PIL image."
            )

        if frame.size == 0:
            raise ValueError(
                "Frame contains no pixels."
            )

        if frame.dtype != np.uint8:
            raise ValueError(
                "OpenCV frames must use uint8 pixels."
            )

        if frame.ndim == 2:
            original_image = cv2.cvtColor(
                frame,
                cv2.COLOR_GRAY2BGR,
            )
        elif frame.ndim == 3 and frame.shape[2] == 3:
            original_image = frame.copy()
        elif frame.ndim == 3 and frame.shape[2] == 4:
            original_image = cv2.cvtColor(
                frame,
                cv2.COLOR_BGRA2BGR,
            )
        else:
            raise ValueError(
                f"Unsupported OpenCV frame shape: {frame.shape}"
            )

        if (
            original_image.shape[0] == 0
            or original_image.shape[1] == 0
        ):
            raise ValueError(
                "Frame dimensions must be greater than zero."
            )

        rgb_image = cv2.cvtColor(
            original_image,
            cv2.COLOR_BGR2RGB,
        )

        return original_image, Image.fromarray(rgb_image)

    def _process_frame(
        self,
        original_image,
        image,
        width=None,
        height=None,
        plate_confidence_threshold=None,
        plate_image_size=None,
        stage_timings=None,
    ):
        height = (
            height
            if height is not None
            else original_image.shape[0]
        )
        width = (
            width
            if width is not None
            else original_image.shape[1]
        )

        annotated_image = original_image.copy()
        processed_vehicles = []

        # --------------------------------------------------
        # 1. VEHICLE DETECTION
        # --------------------------------------------------

        stage_started = (
            time.perf_counter()
            if stage_timings is not None
            else None
        )
        vehicles = self.inference_service.detect_vehicles(image)
        self._record_stage_time(
            stage_timings,
            "vehicle_detection_ms",
            stage_started,
        )

        # --------------------------------------------------
        # 2. PROCESS EACH DETECTED VEHICLE
        # --------------------------------------------------

        for index, vehicle in enumerate(
            vehicles,
            start=1
        ):

            bbox = vehicle["bbox"]

            # Convert and clamp vehicle coordinates.
            x1 = max(
                0,
                min(int(bbox["x1"]), width - 1)
            )

            y1 = max(
                0,
                min(int(bbox["y1"]), height - 1)
            )

            x2 = max(
                0,
                min(int(bbox["x2"]), width)
            )

            y2 = max(
                0,
                min(int(bbox["y2"]), height)
            )

            plate_results = []

            # Ignore invalid vehicle bounding boxes.
            if x2 <= x1 or y2 <= y1:
                continue

            # --------------------------------------------------
            # VEHICLE ANNOTATION
            # --------------------------------------------------

            cv2.rectangle(
                annotated_image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            vehicle_label = (
                f'{vehicle["class_name"]} '
                f'{vehicle["confidence"] * 100:.1f}%'
            )

            cv2.putText(
                annotated_image,
                vehicle_label,
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

            # --------------------------------------------------
            # VEHICLE CROP
            # --------------------------------------------------

            vehicle_crop = original_image[
                y1:y2,
                x1:x2
            ]

            if vehicle_crop.size == 0:
                continue

            # --------------------------------------------------
            # 3. LICENSE PLATE DETECTION
            # --------------------------------------------------

            stage_started = (
                time.perf_counter()
                if stage_timings is not None
                else None
            )
            if (
                plate_confidence_threshold is None
                and plate_image_size is None
            ):
                plate_detections = self.inference_service.detect_plates(
                    vehicle_crop
                )
            else:
                plate_detections = self.inference_service.detect_plates(
                    vehicle_crop,
                    confidence_threshold=plate_confidence_threshold,
                    image_size=plate_image_size,
                )
            self._record_stage_time(
                stage_timings,
                "plate_detection_ms",
                stage_started,
            )

            # --------------------------------------------------
            # 4. PROCESS EACH DETECTED PLATE
            # --------------------------------------------------

            for plate in plate_detections:

                plate_bbox = plate["bbox"]

                crop_height, crop_width = (
                    vehicle_crop.shape[:2]
                )

                # Coordinates relative to vehicle crop.
                px1 = max(
                    0,
                    min(int(plate_bbox["x1"]), crop_width - 1)
                )

                py1 = max(
                    0,
                    min(int(plate_bbox["y1"]), crop_height - 1)
                )

                px2 = max(
                    0,
                    min(int(plate_bbox["x2"]), crop_width)
                )

                py2 = max(
                    0,
                    min(int(plate_bbox["y2"]), crop_height)
                )

                # Ignore invalid plate bounding boxes.
                if px2 <= px1 or py2 <= py1:
                    continue

                # --------------------------------------------------
                # ORIGINAL IMAGE COORDINATES
                # --------------------------------------------------

                absolute_x1 = px1 + x1
                absolute_y1 = py1 + y1
                absolute_x2 = px2 + x1
                absolute_y2 = py2 + y1

                # --------------------------------------------------
                # PLATE IMAGE CROP
                # --------------------------------------------------

                plate_crop = vehicle_crop[
                    py1:py2,
                    px1:px2
                ]

                if plate_crop.size == 0:
                    continue

                # --------------------------------------------------
                # 5. PLATE QUALITY ANALYSIS
                # --------------------------------------------------

                stage_started = (
                    time.perf_counter()
                    if stage_timings is not None
                    else None
                )
                quality_result = (
                    self.inference_service
                    .analyze_plate_quality(
                        plate_crop
                    )
                )

                quality_score = float(
                    quality_result.get(
                        "quality_score",
                        0.0
                    )
                )

                enhancement_required = (
                    quality_score < 80
                )

                # --------------------------------------------------
                # 6. PLATE VISIBILITY ANALYSIS
                # --------------------------------------------------

                visibility_result = (
                    self.inference_service
                    .analyze_plate_visibility(
                        plate_crop,
                        bbox={
                            "x1": px1,
                            "y1": py1,
                            "x2": px2,
                            "y2": py2
                        },
                        parent_shape=vehicle_crop.shape
                    )
                )
                self._record_stage_time(
                    stage_timings,
                    "plate_quality_visibility_ms",
                    stage_started,
                )

                # --------------------------------------------------
                # 7. IMAGE ENHANCEMENT
                # --------------------------------------------------

                enhanced_images = {}

                enhancement_variants = []

                if enhancement_required:

                    stage_started = (
                        time.perf_counter()
                        if stage_timings is not None
                        else None
                    )
                    enhanced_images = (
                        self.inference_service
                        .enhance_plate(
                            plate_crop
                        )
                    )
                    self._record_stage_time(
                        stage_timings,
                        "enhancement_ms",
                        stage_started,
                    )

                    enhancement_variants = list(
                        enhanced_images.keys()
                    )
                    if plate_confidence_threshold is not None:
                        enhanced_images = {
                            "original": plate_crop,
                            **enhanced_images,
                        }

                # --------------------------------------------------
                # 8. OCR RECOGNITION AND VALIDATION
                # --------------------------------------------------

                ocr_result = {
                    "success": False,
                    "raw_text": "",
                    "recognized_text": "",
                    "confidence": 0.0,
                    "confidence_percent": 0.0,
                    "format_valid": False,
                    "status": "not_processed",
                    "reason": "ocr_not_run",
                    "model": None,
                    "selected_variant": None,
                    "candidates": []
                }

                stage_started = (
                    time.perf_counter()
                    if stage_timings is not None
                    else None
                )
                try:

                    # Reuse existing enhancement results.
                    # No duplicate enhancement execution.
                    if enhancement_required and enhanced_images:

                        ocr_input = enhanced_images

                    else:

                        ocr_input = plate_crop

                    ocr_result = (
                        self.inference_service
                        .recognize_plate(
                            ocr_input
                        )
                    )

                except Exception as error:

                    # OCR failure should not stop the
                    # remaining vehicle and plate processing.

                    ocr_result = {
                        "success": False,
                        "raw_text": "",
                        "recognized_text": "",
                        "confidence": 0.0,
                        "confidence_percent": 0.0,
                        "format_valid": False,
                        "status": "error",
                        "reason": str(error),
                        "model": None,
                        "selected_variant": None,
                        "candidates": []
                    }
                finally:
                    self._record_stage_time(
                        stage_timings,
                        "ocr_ms",
                        stage_started,
                    )

                # --------------------------------------------------
                # 9. PLATE ANNOTATION
                # --------------------------------------------------

                cv2.rectangle(
                    annotated_image,
                    (absolute_x1, absolute_y1),
                    (absolute_x2, absolute_y2),
                    (255, 0, 0),
                    3
                )

                plate_label = (
                    f'PLATE '
                    f'{plate["confidence"] * 100:.1f}%'
                )

                cv2.putText(
                    annotated_image,
                    plate_label,
                    (
                        absolute_x1,
                        max(absolute_y1 - 10, 25)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2,
                    cv2.LINE_AA
                )

                # --------------------------------------------------
                # 10. STORE PLATE RESULT
                # --------------------------------------------------

                plate_results.append({

                    "confidence": plate["confidence"],

                    "bbox": {
                        "x1": absolute_x1,
                        "y1": absolute_y1,
                        "x2": absolute_x2,
                        "y2": absolute_y2
                    },

                    "quality": quality_result,

                    "visibility": visibility_result,

                    "enhancement_required": (
                        enhancement_required
                    ),

                    "enhancement_variants": (
                        enhancement_variants
                    ),

                    "ocr": {

                        "success": ocr_result.get(
                            "success",
                            False
                        ),

                        "raw_text": ocr_result.get(
                            "raw_text",
                            ""
                        ),

                        "recognized_text": ocr_result.get(
                            "recognized_text",
                            ""
                        ),

                        "confidence": ocr_result.get(
                            "confidence",
                            0.0
                        ),

                        "confidence_percent": ocr_result.get(
                            "confidence_percent",
                            0.0
                        ),

                        "format_valid": ocr_result.get(
                            "format_valid",
                            False
                        ),

                        "status": ocr_result.get(
                            "status",
                            "not_processed"
                        ),

                        "reason": ocr_result.get(
                            "reason",
                            ""
                        ),

                        "model": ocr_result.get(
                            "model"
                        ),

                        "selected_variant": ocr_result.get(
                            "selected_variant"
                        ),

                        "candidates": ocr_result.get(
                            "candidates",
                            []
                        )
                    }
                })

            # --------------------------------------------------
            # 11. STORE VEHICLE RESULT
            # --------------------------------------------------

            processed_vehicles.append({

                "vehicle_id": index,

                "vehicle_type": vehicle["class_name"],

                "confidence": vehicle["confidence"],

                "bbox": {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                },

                "license_plates": plate_results
            })

        plates_detected = sum(
            len(vehicle["license_plates"])
            for vehicle in processed_vehicles
        )

        ocr_results = sum(
            1
            for vehicle in processed_vehicles
            for plate in vehicle["license_plates"]
            if plate.get("ocr", {}).get("recognized_text")
        )

        validated_plates = sum(
            1
            for vehicle in processed_vehicles
            for plate in vehicle["license_plates"]
            if (
                plate.get("ocr", {}).get("status")
                == "accepted"
            )
        )

        result = {
            "success": True,
            "frame": {
                "width": width,
                "height": height,
            },
            "summary": {
                "vehicles_detected": len(processed_vehicles),
                "plates_detected": plates_detected,
                "ocr_results": ocr_results,
                "validated_plates": validated_plates,
            },
            "vehicles": processed_vehicles
        }

        return result, annotated_image

    @staticmethod
    def _record_stage_time(stage_timings, stage_name, started_at):
        if stage_timings is not None and started_at is not None:
            stage_timings[stage_name] = (
                stage_timings.get(stage_name, 0.0)
                + (time.perf_counter() - started_at) * 1000
            )
