import unittest
import threading
from unittest.mock import Mock

import numpy as np
from PIL import Image

from app.pipeline.anpr_pipeline import ANPRPipeline


class FramePipelineTests(unittest.TestCase):
    def setUp(self):
        self.inference_service = Mock()
        self.inference_service.detect_vehicles.return_value = [
            {
                "class_id": 2,
                "class_name": "car",
                "confidence": 0.97,
                "bbox": {
                    "x1": 5,
                    "y1": 5,
                    "x2": 95,
                    "y2": 75,
                },
            }
        ]
        self.inference_service.detect_plates.return_value = [
            {
                "confidence": 0.91,
                "bbox": {
                    "x1": 10,
                    "y1": 30,
                    "x2": 70,
                    "y2": 50,
                },
            }
        ]
        self.inference_service.analyze_plate_quality.return_value = {
            "valid": True,
            "status": "good",
            "quality_score": 90.0,
        }
        self.inference_service.analyze_plate_visibility.return_value = {
            "valid": True,
            "status": "good",
            "visibility_score": 80.0,
        }
        self.inference_service.recognize_plate.return_value = {
            "success": True,
            "raw_text": "KA01MN9787",
            "recognized_text": "KA01MN9787",
            "confidence": 0.91,
            "confidence_percent": 91.0,
            "format_valid": True,
            "status": "accepted",
            "reason": "format_and_confidence_passed",
            "model": "test-model",
            "selected_variant": "original",
            "candidates": [],
        }

        self.pipeline = ANPRPipeline.__new__(ANPRPipeline)
        self.pipeline.inference_service = self.inference_service
        self.pipeline.inference_lock = threading.RLock()

    def assert_frame_result(self, result, width, height):
        self.assertTrue(result["success"])
        self.assertEqual(
            result["frame"],
            {"width": width, "height": height},
        )
        self.assertGreaterEqual(result["processing"]["time_ms"], 0)
        self.assertEqual(
            result["summary"],
            {
                "vehicles_detected": 1,
                "plates_detected": 1,
                "ocr_results": 1,
                "validated_plates": 1,
            },
        )

        vehicle = result["vehicles"][0]
        self.assertEqual(vehicle["vehicle_id"], 1)
        self.assertEqual(vehicle["confidence"], 0.97)
        self.assertEqual(
            vehicle["bbox"],
            {"x1": 5, "y1": 5, "x2": width - 5, "y2": height - 5},
        )

        plate = vehicle["license_plates"][0]
        self.assertEqual(plate["confidence"], 0.91)
        self.assertEqual(
            plate["bbox"],
            {"x1": 15, "y1": 35, "x2": 75, "y2": 55},
        )
        self.assertEqual(plate["ocr"]["recognized_text"], "KA01MN9787")
        self.assertEqual(plate["ocr"]["confidence"], 0.91)
        self.assertEqual(plate["ocr"]["status"], "accepted")
        self.assertTrue(plate["ocr"]["format_valid"])
        self.assertNotIn("track_id", vehicle)

    def test_process_frame_accepts_opencv_bgr_array(self):
        frame = np.zeros((80, 100, 3), dtype=np.uint8)
        frame[:] = (10, 20, 30)

        result, annotated_frame = self.pipeline.process_frame(frame)

        self.assert_frame_result(result, width=100, height=80)
        self.assertEqual(annotated_frame.shape, frame.shape)
        self.assertEqual(annotated_frame.dtype, np.uint8)
        self.assertFalse(np.shares_memory(annotated_frame, frame))
        self.assertEqual(
            self.inference_service.detect_vehicles.call_args.args[0].getpixel(
                (0, 0)
            ),
            (30, 20, 10),
        )
        self.assertIs(
            self.pipeline.inference_service,
            self.inference_service,
        )

    def test_process_frame_accepts_pil_image(self):
        frame = Image.new("RGBA", (100, 80), color=(30, 60, 90, 120))

        result, annotated_frame = self.pipeline.process_frame(frame)

        self.assert_frame_result(result, width=100, height=80)
        self.assertEqual(annotated_frame.shape, (80, 100, 3))
        self.assertEqual(
            self.inference_service.detect_vehicles.call_args.args[0].getpixel(
                (0, 0)
            ),
            (30, 60, 90),
        )

    def test_process_frame_accepts_grayscale_array(self):
        frame = np.zeros((80, 100), dtype=np.uint8)

        result, annotated_frame = self.pipeline.process_frame(frame)

        self.assert_frame_result(result, width=100, height=80)
        self.assertEqual(annotated_frame.shape, (80, 100, 3))

    def test_process_live_frame_uses_live_plate_confidence_and_records_stages(self):
        frame = np.zeros((80, 100, 3), dtype=np.uint8)
        timings = {}

        result, annotated_frame = self.pipeline.process_live_frame(
            frame,
            plate_confidence_threshold=0.60,
            stage_timings=timings,
        )

        self.assert_frame_result(result, width=100, height=80)
        self.assertEqual(annotated_frame.shape, frame.shape)
        self.inference_service.detect_plates.assert_called_once()
        self.assertEqual(
            self.inference_service.detect_plates.call_args.kwargs[
                "confidence_threshold"
            ],
            0.60,
        )
        self.assertIn("vehicle_detection_ms", timings)
        self.assertIn("plate_detection_ms", timings)
        self.assertIn("plate_quality_visibility_ms", timings)
        self.assertIn("ocr_ms", timings)

    def test_process_live_frame_deduplicates_overlapping_plate_detections(self):
        self.inference_service.detect_vehicles.return_value = [
            {
                "class_id": 2,
                "class_name": "car",
                "confidence": 0.9,
                "bbox": {"x1": 0, "y1": 0, "x2": 60, "y2": 60},
            },
            {
                "class_id": 2,
                "class_name": "car",
                "confidence": 0.9,
                "bbox": {"x1": 5, "y1": 0, "x2": 65, "y2": 60},
            },
        ]
        self.inference_service.detect_plates.side_effect = [
            [{
                "confidence": 0.8,
                "bbox": {"x1": 10, "y1": 30, "x2": 40, "y2": 40},
            }],
            [{
                "confidence": 0.9,
                "bbox": {"x1": 5, "y1": 30, "x2": 35, "y2": 40},
            }],
        ]

        result, _annotated = self.pipeline.process_live_frame(
            np.zeros((80, 100, 3), dtype=np.uint8),
            plate_confidence_threshold=0.60,
        )

        plates = [
            plate
            for vehicle in result["vehicles"]
            for plate in vehicle["license_plates"]
        ]
        self.assertEqual(len(plates), 1)
        self.assertEqual(plates[0]["confidence"], 0.9)
        self.assertEqual(result["summary"]["plates_detected"], 1)

    def test_live_enhancement_candidates_keep_original_crop_fallback(self):
        frame = np.zeros((80, 100, 3), dtype=np.uint8)
        self.inference_service.analyze_plate_quality.return_value = {
            "valid": True,
            "status": "poor",
            "quality_score": 40.0,
        }
        self.inference_service.enhance_plate.return_value = {
            "original_gray": np.zeros((20, 60), dtype=np.uint8),
        }

        self.pipeline.process_live_frame(
            frame,
            plate_confidence_threshold=0.60,
        )

        ocr_input = self.inference_service.recognize_plate.call_args.args[0]
        self.assertIn("original", ocr_input)
        self.assertIn("original_gray", ocr_input)
        self.assertEqual(ocr_input["original"].shape, (20, 60, 3))

    def test_process_frame_rejects_empty_or_unsupported_inputs(self):
        with self.assertRaisesRegex(ValueError, "contains no pixels"):
            self.pipeline.process_frame(np.empty((0, 0, 3), dtype=np.uint8))

        with self.assertRaisesRegex(ValueError, "uint8"):
            self.pipeline.process_frame(np.zeros((10, 10), dtype=np.float32))

        with self.assertRaisesRegex(TypeError, "NumPy array or a PIL image"):
            self.pipeline.process_frame("frame.jpg")


if __name__ == "__main__":
    unittest.main()
