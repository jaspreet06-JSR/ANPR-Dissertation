import threading
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes_live import router as live_router
from app.services.live_camera_service import (
    LiveCameraCapacityError,
    LiveCameraService,
    LiveCameraSettings,
)
from app.services.video_job_service import (
    VideoJobService,
    VideoJobSettings,
)


def make_jpeg(width=64, height=48):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    encoded, buffer = cv2.imencode(".jpg", frame)
    if not encoded:
        raise RuntimeError("Test JPEG encoding failed.")
    return buffer.tobytes()


def fake_frame_result():
    return {
        "success": True,
        "frame": {"width": 64, "height": 48},
        "summary": {
            "vehicles_detected": 1,
            "plates_detected": 1,
        },
        "vehicles": [
            {
                "vehicle_type": "car",
                "confidence": 0.95,
                "bbox": {
                    "x1": 3,
                    "y1": 3,
                    "x2": 61,
                    "y2": 45,
                },
                "license_plates": [
                    {
                        "confidence": 0.91,
                        "bbox": {
                            "x1": 12,
                            "y1": 28,
                            "x2": 48,
                            "y2": 39,
                        },
                        "ocr": {
                            "recognized_text": "KA01MN9787",
                            "raw_text": "KA01MN9787",
                            "confidence": 0.89,
                            "format_valid": True,
                            "status": "accepted",
                            "reason": "format_and_confidence_passed",
                        },
                    }
                ],
            }
        ],
    }


class FakePipeline:
    def __init__(self):
        self.calls = 0
        self.plate_confidence_threshold = None

    def process_frame(self, frame):
        self.calls += 1
        return fake_frame_result(), frame.copy()

    def process_live_frame(self, frame, plate_confidence_threshold):
        self.plate_confidence_threshold = plate_confidence_threshold
        return self.process_frame(frame)


class FakeTracker:
    def __init__(self, track_id):
        self.track_id = track_id

    def update(self, detections, frame):
        rows = []
        for detection_index, detection in enumerate(detections.data):
            rows.append([
                *detection[:4],
                self.track_id,
                detection[4],
                detection[5],
                detection_index,
            ])
        return np.asarray(rows, dtype=np.float32).reshape(-1, 8)


class FakeTrackerFactory:
    def __init__(self):
        self.next_track_id = 20
        self.instances = []

    def __call__(self, frame_rate):
        tracker = FakeTracker(self.next_track_id)
        self.next_track_id += 1
        self.instances.append(tracker)
        return tracker


def make_test_app(service):
    app = FastAPI()
    app.state.live_camera_service = service
    app.include_router(live_router)
    return app


class LiveCameraWebSocketTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = FakePipeline()
        self.tracker_factory = FakeTrackerFactory()
        self.service = LiveCameraService(
            self.pipeline,
            settings=LiveCameraSettings(
                sampling_rate_fps=1000,
                max_frame_width=64,
                max_frame_height=48,
            ),
            tracker_factory=self.tracker_factory,
        )
        self.client = TestClient(make_test_app(self.service))

    def tearDown(self):
        self.client.close()
        self.service.close_all()

    def test_connection_processes_recognition_and_cleans_session(self):
        with self.client.websocket_connect("/api/live/ws") as websocket:
            started = websocket.receive_json()
            self.assertEqual(started["type"], "session_started")
            self.assertEqual(started["sampling_rate_fps"], 1000)
            self.assertEqual(self.service.session_count(), 1)

            websocket.send_bytes(make_jpeg())
            result = websocket.receive_json()

            self.assertEqual(result["type"], "frame_result")
            self.assertEqual(result["frame"], {"width": 64, "height": 48})
            self.assertGreaterEqual(result["inference_latency_ms"], 0)
            self.assertEqual(result["summary"]["active_tracks"], 1)
            self.assertEqual(
                result["vehicles"][0]["track_id"],
                20,
            )
            self.assertEqual(
                result["recognitions"][0]["selected_plate"][
                    "recognized_text"
                ],
                "KA01MN9787",
            )
            self.assertEqual(
                result["recognitions"][0]["selected_plate"][
                    "validation_status"
                ],
                "review_required",
            )
            self.assertEqual(
                result["recognitions"][0]["selected_plate"]["reason"],
                "awaiting_repeated_accepted_observation",
            )
            self.assertEqual(
                result["recognitions"][0]["observations"][0]["raw_text"],
                "KA01MN9787",
            )
            self.assertEqual(
                result["vehicles"][0]["license_plates"][0]["raw_text"],
                "KA01MN9787",
            )
            self.assertEqual(self.pipeline.plate_confidence_threshold, 0.60)

            time.sleep(0.005)
            websocket.send_bytes(make_jpeg())
            repeated_result = websocket.receive_json()
            self.assertEqual(
                repeated_result["recognitions"][0]["selected_plate"][
                    "validation_status"
                ],
                "accepted",
            )
            self.assertEqual(
                repeated_result["recognitions"][0]["selected_plate"][
                    "accepted_observation_count"
                ],
                2,
            )

        self.assertEqual(self.service.session_count(), 0)

    def test_malformed_and_non_jpeg_frames_return_errors(self):
        with self.client.websocket_connect("/api/live/ws") as websocket:
            websocket.receive_json()

            websocket.send_bytes(b"not an image")
            malformed = websocket.receive_json()
            self.assertEqual(malformed["type"], "frame_error")
            self.assertEqual(malformed["code"], "invalid_jpeg")

            png_frame = np.zeros((48, 64, 3), dtype=np.uint8)
            encoded, png_bytes = cv2.imencode(".png", png_frame)
            self.assertTrue(encoded)
            websocket.send_bytes(png_bytes.tobytes())
            wrong_format = websocket.receive_json()
            self.assertEqual(wrong_format["type"], "frame_error")
            self.assertEqual(wrong_format["code"], "invalid_jpeg")

            websocket.send_bytes(b"x" * (2 * 1024 * 1024 + 1))
            oversized_payload = websocket.receive_json()
            self.assertEqual(oversized_payload["type"], "frame_error")
            self.assertEqual(oversized_payload["code"], "frame_too_large")

            websocket.send_bytes(make_jpeg(width=80, height=48))
            oversized_dimensions = websocket.receive_json()
            self.assertEqual(
                oversized_dimensions["code"],
                "frame_dimensions_exceeded",
            )

        self.assertEqual(self.pipeline.calls, 0)

    def test_sessions_have_independent_trackers_and_recognition_state(self):
        with (
            self.client.websocket_connect("/api/live/ws") as first,
            self.client.websocket_connect("/api/live/ws") as second,
        ):
            first_started = first.receive_json()
            second_started = second.receive_json()
            self.assertNotEqual(
                first_started["session_id"],
                second_started["session_id"],
            )
            self.assertIsNot(
                self.tracker_factory.instances[0],
                self.tracker_factory.instances[1],
            )

            first.send_bytes(make_jpeg())
            first_result = first.receive_json()
            second.send_bytes(make_jpeg())
            second_result = second.receive_json()

            self.assertEqual(
                first_result["recognitions"][0]["track_id"],
                20,
            )
            self.assertEqual(
                second_result["recognitions"][0]["track_id"],
                21,
            )
            self.assertEqual(first_result["recognitions"][0]["observation_count"], 1)
            self.assertEqual(second_result["recognitions"][0]["observation_count"], 1)

        self.assertEqual(self.service.session_count(), 0)

    def test_session_capacity_is_bounded(self):
        first = self.service.create_session()
        second = self.service.create_session()
        with self.assertRaises(LiveCameraCapacityError):
            self.service.create_session()
        self.service.close_session(first.session_id)
        third = self.service.create_session()
        self.assertNotEqual(third.session_id, second.session_id)


class LiveCameraConcurrencyTests(unittest.TestCase):
    def test_live_plate_confidence_setting_is_validated(self):
        with self.assertRaisesRegex(ValueError, "plate_confidence_threshold"):
            LiveCameraSettings(plate_confidence_threshold=1.1)

    def test_video_and_live_services_share_pipeline_inference_lock(self):
        pipeline = FakePipeline()
        pipeline.inference_lock = threading.RLock()
        with tempfile.TemporaryDirectory() as temp_dir:
            video_service = VideoJobService(
                pipeline,
                settings=VideoJobSettings(),
                storage_root=temp_dir,
                video_pipeline=object(),
            )
            live_service = LiveCameraService(pipeline)
            try:
                self.assertIs(
                    video_service._inference_lock,
                    pipeline.inference_lock,
                )
                self.assertIs(
                    live_service.inference_lock,
                    pipeline.inference_lock,
                )
            finally:
                video_service.shutdown()
                live_service.close_all()

    def test_busy_inference_is_skipped_without_a_queued_frame(self):
        entered_inference = threading.Event()
        release_inference = threading.Event()

        class BlockingPipeline:
            def __init__(self):
                self.active = 0
                self.maximum_active = 0
                self.lock = threading.Lock()

            def process_frame(self, frame):
                with self.lock:
                    self.active += 1
                    self.maximum_active = max(
                        self.maximum_active,
                        self.active,
                    )
                entered_inference.set()
                release_inference.wait(timeout=2)
                with self.lock:
                    self.active -= 1
                return {"vehicles": []}, frame.copy()

        pipeline = BlockingPipeline()
        service = LiveCameraService(
            pipeline,
            settings=LiveCameraSettings(sampling_rate_fps=1000),
            tracker_factory=lambda frame_rate: FakeTracker(50),
        )
        first_session = service.create_session()
        second_session = service.create_session()
        jpeg = make_jpeg()

        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                first_future = executor.submit(
                    service.process_jpeg,
                    first_session.session_id,
                    jpeg,
                )
                self.assertTrue(entered_inference.wait(timeout=2))
                second_result = service.process_jpeg(
                    second_session.session_id,
                    jpeg,
                )
                release_inference.set()
                first_result = first_future.result(timeout=2)

            self.assertEqual(first_result["type"], "frame_result")
            self.assertEqual(second_result["type"], "frame_skipped")
            self.assertEqual(second_result["reason"], "inference_busy")
            self.assertEqual(pipeline.maximum_active, 1)
        finally:
            release_inference.set()
            service.close_all()


if __name__ == "__main__":
    unittest.main()
