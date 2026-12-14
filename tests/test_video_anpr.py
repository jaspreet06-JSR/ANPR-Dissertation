import asyncio
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.routes_video import router as video_router
from app.pipeline.video_anpr_pipeline import (
    OCRObservationAggregator,
    VideoANPRPipeline,
    VideoCancelledError,
    VideoProcessingError,
)
from app.services.video_job_service import (
    VideoInputError,
    VideoJobService,
    VideoJobSettings,
)


class FakeCapture:
    def __init__(
        self,
        frames,
        fps=4.0,
        frame_count=None,
        opened=True,
        fourcc=None,
        timestamps=None,
    ):
        self.frames = frames
        self.fps = fps
        self.frame_count = (
            len(frames) if frame_count is None else frame_count
        )
        self.opened = opened
        self.fourcc = (
            cv2.VideoWriter_fourcc(*"avc1")
            if fourcc is None
            else fourcc
        )
        self.timestamps = timestamps
        self.position = 0
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        if self.position >= len(self.frames):
            return False, None
        frame = self.frames[self.position]
        self.position += 1
        return True, frame.copy()

    def get(self, property_id):
        if property_id == cv2.CAP_PROP_FPS:
            return self.fps
        if property_id == cv2.CAP_PROP_FRAME_COUNT:
            return self.frame_count
        if property_id == cv2.CAP_PROP_FOURCC:
            return self.fourcc
        if property_id == cv2.CAP_PROP_POS_MSEC:
            if self.timestamps is None or self.position == 0:
                return 0
            return self.timestamps[self.position - 1]
        return 0

    def release(self):
        self.released = True


class FakeWriter:
    def __init__(self, path, fps, frame_shape=(32, 48, 3)):
        self.path = Path(path)
        self.fps = fps
        self.frame_shape = frame_shape
        self.frames = []
        self.released = False

    def isOpened(self):
        return True

    def write(self, frame):
        self.frames.append(frame.copy())

    def release(self):
        self.released = True
        self.path.write_bytes(
            b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isom"
        )


class FakeTracker:
    def __init__(self, frame_rate):
        self.frame_rate = frame_rate

    def update(self, detections, frame):
        rows = []
        for detection_index, detection in enumerate(detections.data):
            rows.append([
                *detection[:4],
                17,
                detection[4],
                detection[5],
                detection_index,
            ])
        return np.asarray(rows, dtype=np.float32).reshape(-1, 8)


def frame_result(text="KA01MN9787"):
    return {
        "vehicles": [
            {
                "vehicle_id": 1,
                "vehicle_type": "car",
                "confidence": 0.96,
                "bbox": {
                    "x1": 2,
                    "y1": 2,
                    "x2": 44,
                    "y2": 29,
                },
                "license_plates": [
                    {
                        "confidence": 0.93,
                        "bbox": {
                            "x1": 8,
                            "y1": 15,
                            "x2": 38,
                            "y2": 24,
                        },
                        "quality": {"quality_score": 88.0},
                        "ocr": {
                            "raw_text": text,
                            "recognized_text": text,
                            "confidence": 0.92,
                            "format_valid": True,
                            "status": "accepted",
                            "reason": "format_and_confidence_passed",
                        },
                    }
                ],
            }
        ]
    }


class FakeVideoPipeline:
    def __init__(self, block_event=None, started_event=None):
        self.block_event = block_event
        self.started_event = started_event

    def process_video(
        self,
        input_path,
        output_path,
        cancel_event=None,
        progress_callback=None,
    ):
        if self.started_event is not None:
            self.started_event.set()
        if self.block_event is not None:
            while not self.block_event.wait(0.01):
                if cancel_event.is_set():
                    raise VideoCancelledError()
        if cancel_event is not None and cancel_event.is_set():
            raise VideoCancelledError()
        output_path.write_bytes(b"validated fake output")
        if progress_callback:
            progress_callback({
                "frames_processed": 1,
                "total_frames": 1,
                "frames_sampled": 1,
            })
        return {
            "video": {"frames_processed": 1, "frames_sampled": 1},
            "summary": {
                "vehicles_tracked": 1,
                "plates_recognized": 1,
                "observations": 1,
            },
            "vehicles": [],
        }


class FakeUpload:
    def __init__(self, filename="sample.mp4", content=b"video"):
        self.filename = filename
        self.content_type = (
            "video/x-msvideo"
            if filename.endswith(".avi")
            else "video/mp4"
        )
        self.content = content
        self.position = 0

    async def read(self, size):
        chunk = self.content[self.position:self.position + size]
        self.position += len(chunk)
        return chunk


class VideoPipelineTests(unittest.TestCase):
    def test_video_samples_frames_tracks_and_aggregates_ocr(self):
        frames = [
            np.zeros((32, 48, 3), dtype=np.uint8)
            for _ in range(4)
        ]
        writer_instances = []
        writer_fourccs = []
        capture_instances = []
        tracker_instances = []

        def capture_factory(path):
            if str(path).endswith("annotated.mp4"):
                writer = writer_instances[-1]
                capture = FakeCapture(
                    [frame.copy() for frame in writer.frames],
                    fps=writer.fps,
                )
            else:
                capture = FakeCapture(frames)
            capture_instances.append(capture)
            return capture

        def writer_factory(path, fourcc, fps, size):
            writer_fourccs.append(fourcc)
            writer = FakeWriter(path, fps)
            writer_instances.append(writer)
            return writer

        def tracker_factory(frame_rate):
            tracker = FakeTracker(frame_rate)
            tracker_instances.append(tracker)
            return tracker

        class FakeANPRPipeline:
            def __init__(self):
                self.frames_processed = 0

            def process_frame(self, frame):
                self.frames_processed += 1
                return frame_result(), frame.copy()

        anpr_pipeline = FakeANPRPipeline()
        pipeline = VideoANPRPipeline(
            anpr_pipeline,
            sampling_rate_fps=2.0,
            capture_factory=capture_factory,
            writer_factory=writer_factory,
            tracker_factory=tracker_factory,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "source.mp4"
            output_path = Path(temp_dir) / "annotated.mp4"
            input_path.write_bytes(b"source")
            progress = []

            result = pipeline.process_video(
                input_path,
                output_path,
                progress_callback=progress.append,
            )

        self.assertEqual(anpr_pipeline.frames_processed, 2)
        self.assertEqual(result["video"]["frames_processed"], 4)
        self.assertEqual(result["video"]["frames_sampled"], 2)
        self.assertEqual(result["video"]["frames_written"], 4)
        self.assertEqual(result["video"]["inference_fps"], 2.0)
        self.assertEqual(result["video"]["output_fps"], 4.0)
        self.assertEqual(result["summary"]["vehicles_tracked"], 1)
        self.assertEqual(result["summary"]["plates_recognized"], 1)
        self.assertEqual(result["summary"]["observations"], 2)
        self.assertEqual(
            result["vehicles"][0]["selected_plate"]["recognized_text"],
            "KA01MN9787",
        )
        self.assertEqual(
            result["vehicles"][0]["selected_plate"]["distinct_frames"],
            2,
        )
        self.assertEqual(len(writer_instances[0].frames), 4)
        self.assertEqual(writer_instances[0].fps, 4.0)
        self.assertEqual(
            writer_fourccs,
            [cv2.VideoWriter_fourcc(*"avc1")],
        )
        self.assertEqual(tracker_instances[0].frame_rate, 2.0)
        self.assertTrue(writer_instances[0].released)
        self.assertEqual(progress[-1]["frames_processed"], 4)
        self.assertTrue(all(capture.released for capture in capture_instances))

    def test_30fps_output_preserves_frames_and_reuses_sampled_overlays(self):
        frames = [
            np.zeros((32, 48, 3), dtype=np.uint8)
            for _ in range(61)
        ]
        writer_instances = []
        captures = []

        def capture_factory(path):
            if str(path).endswith("annotated.mp4"):
                writer = writer_instances[-1]
                capture = FakeCapture(
                    [frame.copy() for frame in writer.frames],
                    fps=writer.fps,
                )
            else:
                capture = FakeCapture(
                    frames,
                    fps=30.0,
                    frame_count=len(frames),
                )
            captures.append(capture)
            return capture

        def writer_factory(path, fourcc, fps, size):
            writer = FakeWriter(path, fps)
            writer_instances.append(writer)
            return writer

        class FakeANPRPipeline:
            def __init__(self):
                self.frames_processed = 0

            def process_frame(self, frame):
                self.frames_processed += 1
                return frame_result(), frame.copy()

        anpr_pipeline = FakeANPRPipeline()
        pipeline = VideoANPRPipeline(
            anpr_pipeline,
            sampling_rate_fps=2.5,
            capture_factory=capture_factory,
            writer_factory=writer_factory,
            tracker_factory=FakeTracker,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "source.mp4"
            output_path = Path(temp_dir) / "annotated.mp4"
            input_path.write_bytes(b"source")

            with unittest.mock.patch(
                "app.pipeline.video_anpr_pipeline.cv2.putText",
                wraps=cv2.putText,
            ) as put_text:
                result = pipeline.process_video(input_path, output_path)

        self.assertEqual(anpr_pipeline.frames_processed, 6)
        self.assertEqual(result["video"]["frames_sampled"], 6)
        self.assertEqual(result["video"]["inference_fps"], 2.5)
        self.assertEqual(result["video"]["output_fps"], 30.0)
        self.assertEqual(result["video"]["frames_processed"], 61)
        self.assertEqual(result["video"]["frames_written"], 61)
        self.assertAlmostEqual(
            result["video"]["duration_seconds"],
            61 / 30,
            places=3,
        )
        self.assertEqual(len(writer_instances[0].frames), 61)
        self.assertEqual(writer_instances[0].fps, 30.0)
        self.assertEqual(
            tuple(writer_instances[0].frames[1][2, 2]),
            (0, 255, 0),
        )
        self.assertEqual(
            tuple(writer_instances[0].frames[1][24, 20]),
            (255, 0, 0),
        )
        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertEqual(
            labels.count("ID 17 car KA01MN9787"),
            61,
        )
        self.assertTrue(all(capture.released for capture in captures))

    def test_invalid_fps_and_variable_rate_timestamps_are_rejected(self):
        frame = np.zeros((32, 48, 3), dtype=np.uint8)

        invalid_fps_pipeline = VideoANPRPipeline(
            Mock(),
            capture_factory=lambda path: FakeCapture([frame], fps=0.0),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "source.mp4"
            output_path = Path(temp_dir) / "invalid-fps.mp4"
            input_path.write_bytes(b"source")
            with self.assertRaisesRegex(
                VideoProcessingError,
                "invalid frame-rate metadata",
            ):
                invalid_fps_pipeline.process_video(input_path, output_path)

        timestamps = [0.0, 250.0, 500.0, 700.0]
        variable_capture = FakeCapture(
            [frame] * len(timestamps),
            fps=4.0,
            timestamps=timestamps,
        )

        class FakeANPRPipeline:
            def process_frame(self, source_frame):
                return frame_result(), source_frame.copy()

        variable_pipeline = VideoANPRPipeline(
            FakeANPRPipeline(),
            capture_factory=lambda path: variable_capture,
            tracker_factory=FakeTracker,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "variable.mp4"
            output_path = Path(temp_dir) / "variable-output.mp4"
            input_path.write_bytes(b"source")
            with self.assertRaisesRegex(
                VideoProcessingError,
                "Variable-frame-rate video is not supported",
            ):
                variable_pipeline.process_video(input_path, output_path)

    def test_midstream_resolution_change_is_rejected(self):
        frames = [
            np.zeros((32, 48, 3), dtype=np.uint8),
            np.zeros((40, 48, 3), dtype=np.uint8),
        ]
        capture = FakeCapture(frames, fps=4.0)

        class FakeANPRPipeline:
            def process_frame(self, source_frame):
                return frame_result(), source_frame.copy()

        pipeline = VideoANPRPipeline(
            FakeANPRPipeline(),
            capture_factory=lambda path: capture,
            tracker_factory=FakeTracker,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "changing-resolution.mp4"
            output_path = Path(temp_dir) / "changing-resolution-output.mp4"
            input_path.write_bytes(b"source")
            with self.assertRaisesRegex(
                VideoProcessingError,
                "dimensions changed",
            ):
                pipeline.process_video(input_path, output_path)

        self.assertTrue(capture.released)

    def test_h264_is_the_only_supported_output_codec(self):
        with self.assertRaisesRegex(ValueError, "H.264/AVC"):
            VideoANPRPipeline(Mock(), output_codec="mp4v")

        with self.assertRaisesRegex(ValueError, "H.264/AVC"):
            VideoJobSettings(output_codec="mp4v")

    def test_unavailable_h264_encoder_fails_without_codec_fallback(self):
        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        output_fourccs = []

        class UnavailableWriter:
            def isOpened(self):
                return False

            def release(self):
                pass

        def writer_factory(path, fourcc, fps, size):
            output_fourccs.append(fourcc)
            return UnavailableWriter()

        class FakeANPRPipeline:
            def process_frame(self, source_frame):
                return frame_result(), source_frame.copy()

        pipeline = VideoANPRPipeline(
            FakeANPRPipeline(),
            capture_factory=lambda path: FakeCapture([frame]),
            writer_factory=writer_factory,
            tracker_factory=FakeTracker,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "source.mp4"
            output_path = Path(temp_dir) / "annotated.mp4"
            input_path.write_bytes(b"source")
            with self.assertRaisesRegex(
                VideoProcessingError,
                "H.264.*no incompatible codec fallback",
            ):
                pipeline.process_video(input_path, output_path)

        self.assertEqual(
            output_fourccs,
            [cv2.VideoWriter_fourcc(*"avc1")],
        )

    def test_opencv_avc1_writer_produces_validated_h264_mp4(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "h264-output.mp4"
            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"avc1"),
                2.0,
                (64, 48),
            )
            if not writer.isOpened():
                writer.release()
                self.skipTest(
                    "This OpenCV build has no H.264 (avc1) encoder."
                )

            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            writer.write(frame)
            writer.write(frame)
            writer.release()

            pipeline = VideoANPRPipeline(Mock())
            pipeline._validate_output_video(
                output_path,
                expected_width=64,
                expected_height=48,
                expected_frames=2,
                expected_fps=2.0,
            )

            capture = cv2.VideoCapture(str(output_path))
            fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
            actual_codec = "".join(
                chr((fourcc >> (8 * index)) & 0xFF)
                for index in range(4)
            ).lower()
            capture.release()

            self.assertEqual(output_path.read_bytes()[4:8], b"ftyp")
            self.assertIn(actual_codec, {"avc1", "avc3", "h264"})

    def test_output_validation_rejects_non_h264_mp4(self):
        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        capture = FakeCapture(
            [frame],
            fourcc=cv2.VideoWriter_fourcc(*"mp4v"),
        )
        pipeline = VideoANPRPipeline(
            Mock(),
            capture_factory=lambda path: capture,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "wrong-codec.mp4"
            output_path.write_bytes(
                b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isom"
            )
            with self.assertRaisesRegex(
                VideoProcessingError,
                "not encoded as browser-compatible H.264/AVC",
            ):
                pipeline._validate_output_video(
                    output_path,
                    expected_width=48,
                    expected_height=32,
                    expected_frames=1,
                    expected_fps=4.0,
                )
        self.assertTrue(capture.released)

    def test_tracking_maps_filtered_detections_to_original_vehicle(self):
        tracker = FakeTracker(30)
        vehicles = [
            {
                "vehicle_type": "unsupported",
                "confidence": 0.8,
                "bbox": {"x1": 0, "y1": 0, "x2": 5, "y2": 5},
            },
            {
                "vehicle_type": "car",
                "confidence": 0.9,
                "bbox": {"x1": 5, "y1": 5, "x2": 25, "y2": 20},
                "license_plates": [],
            },
        ]

        tracked = VideoANPRPipeline._update_tracking(
            tracker,
            vehicles,
            np.zeros((32, 48, 3), dtype=np.uint8),
        )

        self.assertEqual(len(tracked), 1)
        self.assertEqual(tracked[0]["vehicle_type"], "car")
        self.assertEqual(tracked[0]["track_id"], 17)

    def test_ocr_aggregation_preserves_observations_and_prefers_validation(self):
        aggregator = OCRObservationAggregator()
        repeated_vehicle = frame_result("REPEATED123")["vehicles"][0]
        repeated_vehicle["license_plates"][0]["ocr"]["format_valid"] = False
        repeated_vehicle["license_plates"][0]["ocr"]["status"] = "rejected"
        for frame_index in (0, 2, 4):
            aggregator.add_vehicle_observation(
                17,
                repeated_vehicle,
                frame_index,
                frame_index / 25,
            )

        valid_vehicle = frame_result("KA01MN9787")["vehicles"][0]
        valid_vehicle["license_plates"][0]["ocr"]["confidence"] = 0.7
        aggregator.add_vehicle_observation(
            17,
            valid_vehicle,
            6,
            6 / 25,
        )

        result = aggregator.results()[0]
        self.assertEqual(len(result["observations"]), 4)
        self.assertEqual(
            result["selected_plate"]["recognized_text"],
            "KA01MN9787",
        )
        self.assertEqual(
            result["selected_plate"]["observation_count"],
            1,
        )


class VideoJobServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.capture = FakeCapture(
            [np.zeros((16, 24, 3), dtype=np.uint8)],
            fps=10,
        )
        self.service = VideoJobService(
            anpr_pipeline=Mock(),
            settings=VideoJobSettings(
                max_upload_bytes=8,
                max_duration_seconds=10,
                sampling_rate_fps=2.5,
                max_concurrent_jobs=1,
            ),
            storage_root=self.temp_dir.name,
            video_pipeline=FakeVideoPipeline(),
            capture_factory=lambda path: self.capture,
        )
        self.addCleanup(self.service.shutdown)
        self.addCleanup(self.temp_dir.cleanup)

    def submit(self, upload=None):
        return asyncio.run(
            self.service.submit_upload(upload or FakeUpload())
        )

    def test_upload_validation_checks_extension_mime_size_and_readability(self):
        with self.assertRaisesRegex(VideoInputError, "format"):
            self.submit(FakeUpload("sample.mov"))

        mismatch = FakeUpload("sample.avi")
        mismatch.content_type = "video/mp4"
        with self.assertRaisesRegex(VideoInputError, "MIME"):
            self.submit(mismatch)

        with self.assertRaisesRegex(VideoInputError, "size"):
            self.submit(FakeUpload(content=b"123456789"))

        unreadable_capture = FakeCapture([], opened=False)
        self.service._capture_factory = lambda path: unreadable_capture
        with self.assertRaisesRegex(VideoInputError, "readable"):
            self.submit()

        duration_capture = FakeCapture(
            [np.zeros((16, 24, 3), dtype=np.uint8)],
            fps=10,
            frame_count=101,
        )
        self.service._capture_factory = lambda path: duration_capture
        with self.assertRaisesRegex(VideoInputError, "duration"):
            self.submit()

        self.assertEqual(list(self.service.work_dir.iterdir()), [])

    def test_completed_job_exposes_results_video_and_cleans_upload(self):
        status = self.submit()
        job = self.service._jobs[status["job_id"]]
        job.future.result(timeout=3)

        completed = self.service.get_status(status["job_id"])
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["progress"]["percent"], 100.0)
        self.assertNotIn("path", str(completed).lower())
        self.assertEqual(
            self.service.get_result(status["job_id"])["job_id"],
            status["job_id"],
        )
        self.assertTrue(
            self.service.get_video_path(status["job_id"]).is_file()
        )
        self.assertEqual(list(self.service.work_dir.iterdir()), [])

        restored = VideoJobService(
            anpr_pipeline=Mock(),
            settings=self.service.settings,
            storage_root=self.temp_dir.name,
            video_pipeline=FakeVideoPipeline(),
            capture_factory=lambda path: self.capture,
        )
        try:
            self.assertEqual(
                restored.get_status(status["job_id"])["status"],
                "completed",
            )
        finally:
            restored.shutdown()

    def test_failed_output_is_not_published_and_upload_is_cleaned(self):
        class MissingOutputPipeline:
            def process_video(self, *args, **kwargs):
                return {"summary": {}, "vehicles": [], "video": {}}

        self.service._video_pipeline = MissingOutputPipeline()
        status = self.submit()
        self.service._jobs[status["job_id"]].future.result(timeout=3)

        failed = self.service.get_status(status["job_id"])
        self.assertEqual(failed["status"], "failed")
        self.assertNotIn("video_url", failed)
        self.assertEqual(list(self.service.work_dir.iterdir()), [])
        self.assertFalse(
            self.service._output_path(status["job_id"]).exists()
        )

    def test_cancelled_job_cleans_temporary_upload_and_output(self):
        started = threading.Event()
        blocker = threading.Event()
        self.service._video_pipeline = FakeVideoPipeline(
            block_event=blocker,
            started_event=started,
        )
        status = self.submit()
        self.assertTrue(started.wait(timeout=2))

        cancelling = self.service.cancel_job(status["job_id"])
        self.assertEqual(cancelling["status"], "cancelling")
        self.service._jobs[status["job_id"]].future.result(timeout=3)

        cancelled = self.service.get_status(status["job_id"])
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(list(self.service.work_dir.iterdir()), [])
        self.assertFalse(
            self.service._output_path(status["job_id"]).exists()
        )

    def test_upload_is_rejected_when_concurrency_limit_is_full(self):
        started = threading.Event()
        blocker = threading.Event()
        self.service._video_pipeline = FakeVideoPipeline(
            block_event=blocker,
            started_event=started,
        )
        status = self.submit()
        self.assertTrue(started.wait(timeout=2))
        with self.assertRaisesRegex(VideoInputError, "capacity"):
            self.submit()

        self.service.cancel_job(status["job_id"])
        self.service._jobs[status["job_id"]].future.result(timeout=3)


class VideoRouteTests(unittest.TestCase):
    def test_video_job_routes_return_public_status_and_download(self):
        temp_dir = tempfile.TemporaryDirectory()
        capture = FakeCapture(
            [np.zeros((16, 24, 3), dtype=np.uint8)],
            fps=10,
        )
        service = VideoJobService(
            anpr_pipeline=Mock(),
            settings=VideoJobSettings(max_upload_bytes=32),
            storage_root=temp_dir.name,
            video_pipeline=FakeVideoPipeline(),
            capture_factory=lambda path: capture,
        )
        app = FastAPI()
        app.state.video_job_service = service
        app.include_router(video_router)

        try:
            async def exercise_routes():
                async with AsyncClient(
                    transport=ASGITransport(app=app),
                    base_url="http://testserver",
                ) as client:
                    response = await client.post(
                        "/api/video/jobs",
                        files={
                            "file": (
                                "sample.mp4",
                                b"video",
                                "video/mp4",
                            )
                        },
                    )
                    self.assertEqual(response.status_code, 202)
                    job_id = response.json()["job_id"]
                    service._jobs[job_id].future.result(timeout=3)

                    status_response = await client.get(
                        f"/api/video/jobs/{job_id}"
                    )
                    self.assertEqual(status_response.status_code, 200)
                    self.assertEqual(
                        status_response.json()["status"],
                        "completed",
                    )

                    result_response = await client.get(
                        f"/api/video/jobs/{job_id}/results"
                    )
                    self.assertEqual(result_response.status_code, 200)
                    self.assertEqual(
                        result_response.json()["job_id"],
                        job_id,
                    )

                    video_response = await client.get(
                        f"/api/video/jobs/{job_id}/video"
                    )
                    self.assertEqual(video_response.status_code, 200)
                    self.assertEqual(
                        video_response.content,
                        b"validated fake output",
                    )

            asyncio.run(exercise_routes())
        finally:
            service.shutdown()
            temp_dir.cleanup()


if __name__ == "__main__":
    unittest.main()
