
from pathlib import Path
from uuid import uuid4
import time

import cv2
from PIL import Image

from app.services.inference_service import InferenceService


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
    # MAIN IMAGE PROCESSING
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

        annotated_image = original_image.copy()

        processed_vehicles = []

        # --------------------------------------------------
        # 2. VEHICLE DETECTION
        # --------------------------------------------------

        vehicles = (
            self.inference_service.detect_vehicles(image)
        )

        # --------------------------------------------------
        # 3. PROCESS EACH DETECTED VEHICLE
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
            # 4. LICENSE PLATE DETECTION
            # --------------------------------------------------

            plate_detections = (
                self.inference_service.detect_plates(
                    vehicle_crop
                )
            )

            # --------------------------------------------------
            # 5. PROCESS EACH DETECTED PLATE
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
                # 6. PLATE QUALITY ANALYSIS
                # --------------------------------------------------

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
                # 7. PLATE VISIBILITY ANALYSIS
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

                # --------------------------------------------------
                # 8. IMAGE ENHANCEMENT
                # --------------------------------------------------

                enhanced_images = {}

                enhancement_variants = []

                if enhancement_required:

                    enhanced_images = (
                        self.inference_service
                        .enhance_plate(
                            plate_crop
                        )
                    )

                    enhancement_variants = list(
                        enhanced_images.keys()
                    )

                # --------------------------------------------------
                # 9. OCR RECOGNITION AND VALIDATION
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

                # --------------------------------------------------
                # 10. PLATE ANNOTATION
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
                # 11. STORE PLATE RESULT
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
            # 12. STORE VEHICLE RESULT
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

        # --------------------------------------------------
        # 13. SAVE ANNOTATED IMAGE
        # --------------------------------------------------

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

        # --------------------------------------------------
        # 14. PROCESSING TIME
        # --------------------------------------------------

        processing_time = (
            time.perf_counter() - start_time
        ) * 1000

        # --------------------------------------------------
        # 15. SUMMARY
        # --------------------------------------------------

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

        # --------------------------------------------------
        # 16. FINAL RESULT
        # --------------------------------------------------

        result = {

            "result_id": result_id,

            "success": True,

            "image": {
                "filename": image_path.name,
                "width": width,
                "height": height
            },

            "files": {
                "annotated_image": (
                    f"/processed/{annotated_filename}"
                )
            },

            "summary": {

                "vehicles_detected": len(
                    processed_vehicles
                ),

                "plates_detected": (
                    plates_detected
                ),

                "ocr_results": (
                    ocr_results
                ),

                "validated_plates": (
                    validated_plates
                )
            },

            "processing": {
                "time_ms": round(
                    processing_time,
                    2
                )
            },

            "vehicles": processed_vehicles
        }

        return result
