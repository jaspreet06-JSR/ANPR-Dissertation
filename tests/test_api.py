import asyncio
import io
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from httpx import ASGITransport, AsyncClient
from PIL import Image

from app.pipeline.anpr_pipeline import ANPRPipeline


# The route constructs its pipeline while the application is imported.
# Avoid loading YOLO and TrOCR models; endpoint tests inject deterministic
# inference results into the real image pipeline instead.
with patch.object(ANPRPipeline, "__init__", return_value=None):
    from app.main import app

from app.api import routes_detection


class FakeInferenceService:
    def __init__(self, vehicles=None):
        self.vehicles = vehicles

    def detect_vehicles(self, image):
        if self.vehicles is not None:
            return self.vehicles

        return [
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

    def detect_plates(self, image):
        return [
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

    def analyze_plate_quality(self, plate_image):
        return {
            "valid": True,
            "status": "good",
            "quality_score": 90.0,
        }

    def analyze_plate_visibility(
        self,
        plate_image,
        bbox=None,
        parent_shape=None,
    ):
        return {
            "valid": True,
            "status": "good",
            "visibility_score": 80.0,
        }

    def recognize_plate(self, plate_image):
        return {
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


class ImageDetectionAPITests(unittest.TestCase):
    def setUp(self):
        self.upload_tempdir = tempfile.TemporaryDirectory()
        self.processed_tempdir = tempfile.TemporaryDirectory()
        self.upload_dir = Path(self.upload_tempdir.name)
        self.processed_dir = Path(self.processed_tempdir.name)

        self.pipeline = ANPRPipeline.__new__(ANPRPipeline)
        self.pipeline.inference_service = FakeInferenceService()
        self.pipeline.inference_lock = threading.RLock()
        self.pipeline.processed_dir = self.processed_dir

        self.pipeline_patch = patch.object(
            routes_detection,
            "pipeline",
            self.pipeline,
        )
        self.pipeline_patch.start()
        self.addCleanup(self.pipeline_patch.stop)

        self.upload_dir_patch = patch.object(
            routes_detection,
            "UPLOAD_DIR",
            self.upload_dir,
        )
        self.upload_dir_patch.start()
        self.addCleanup(self.upload_dir_patch.stop)

        self.result_service = Mock()
        self.result_service_patch = patch.object(
            routes_detection,
            "result_service",
            self.result_service,
        )
        self.result_service_patch.start()
        self.addCleanup(self.result_service_patch.stop)

    def tearDown(self):
        self.upload_tempdir.cleanup()
        self.processed_tempdir.cleanup()

    @staticmethod
    def image_bytes():
        buffer = io.BytesIO()
        Image.new("RGB", (100, 80), color=(80, 120, 160)).save(
            buffer,
            format="JPEG",
        )
        return buffer.getvalue()

    @staticmethod
    async def post_image(filename, content):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.post(
                "/api/detection/image",
                files={
                    "file": (
                        filename,
                        content,
                        "image/jpeg",
                    )
                },
            )

    def request_image(self, filename, content):
        return asyncio.run(self.post_image(filename, content))

    def test_image_endpoint_preserves_response_and_pipeline_fields(self):
        response = self.request_image(
            "sample.jpg",
            self.image_bytes(),
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()

        self.assertEqual(
            set(result),
            {
                "result_id",
                "success",
                "image",
                "files",
                "summary",
                "processing",
                "vehicles",
                "file",
            },
        )
        self.assertTrue(result["success"])
        self.assertEqual(
            set(result["image"]),
            {"filename", "width", "height"},
        )
        self.assertEqual(result["image"]["width"], 100)
        self.assertEqual(result["image"]["height"], 80)
        self.assertEqual(
            set(result["files"]),
            {"annotated_image"},
        )
        self.assertEqual(
            set(result["summary"]),
            {
                "vehicles_detected",
                "plates_detected",
                "ocr_results",
                "validated_plates",
            },
        )
        self.assertEqual(
            result["summary"],
            {
                "vehicles_detected": 1,
                "plates_detected": 1,
                "ocr_results": 1,
                "validated_plates": 1,
            },
        )
        self.assertEqual(set(result["processing"]), {"time_ms"})
        self.assertGreaterEqual(result["processing"]["time_ms"], 0)
        self.assertEqual(
            result["file"]["original_filename"],
            "sample.jpg",
        )
        self.assertEqual(
            result["image"]["filename"],
            result["file"]["saved_filename"],
        )

        vehicle = result["vehicles"][0]
        self.assertEqual(
            set(vehicle),
            {
                "vehicle_id",
                "vehicle_type",
                "confidence",
                "bbox",
                "license_plates",
            },
        )
        self.assertEqual(vehicle["vehicle_type"], "car")
        self.assertEqual(set(vehicle["bbox"]), {"x1", "y1", "x2", "y2"})

        plate = vehicle["license_plates"][0]
        self.assertEqual(
            set(plate),
            {
                "confidence",
                "bbox",
                "quality",
                "visibility",
                "enhancement_required",
                "enhancement_variants",
                "ocr",
            },
        )
        self.assertEqual(
            set(plate["ocr"]),
            {
                "success",
                "raw_text",
                "recognized_text",
                "confidence",
                "confidence_percent",
                "format_valid",
                "status",
                "reason",
                "model",
                "selected_variant",
                "candidates",
            },
        )
        self.assertEqual(plate["ocr"]["recognized_text"], "KA01MN9787")
        self.assertEqual(plate["ocr"]["status"], "accepted")

        annotated_url = result["files"]["annotated_image"]
        annotated_path = self.processed_dir / Path(annotated_url).name
        self.assertTrue(annotated_path.is_file())
        self.result_service.save_result.assert_called_once_with(result)

    def test_image_endpoint_returns_zero_counts_when_no_vehicles_detected(self):
        self.pipeline.inference_service = FakeInferenceService(vehicles=[])

        response = self.request_image(
            "empty-scene.jpg",
            self.image_bytes(),
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["vehicles"], [])
        self.assertEqual(
            result["summary"],
            {
                "vehicles_detected": 0,
                "plates_detected": 0,
                "ocr_results": 0,
                "validated_plates": 0,
            },
        )

    def test_image_endpoint_rejects_unsupported_extension(self):
        response = self.request_image(
            "clip.mp4",
            b"not an image",
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"],
            "Unsupported image format. Use JPG, JPEG, PNG or WEBP.",
        )
        self.assertEqual(list(self.upload_dir.iterdir()), [])
        self.result_service.save_result.assert_not_called()


if __name__ == "__main__":
    unittest.main()
