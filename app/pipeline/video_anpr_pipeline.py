import math
import threading
from pathlib import Path

import cv2
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers import BYTETracker
from ultralytics.trackers.basetrack import BaseTrack
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml

from app.models.vehicle_detector import VehicleDetector


_TRACKER_ID_LOCK = threading.Lock()
_NEXT_TRACKER_ID = 0
H264_MP4_FOURCCS = {"avc1", "avc3", "h264"}


class VideoProcessingError(Exception):
    """Raised when a source or output video cannot be processed safely."""


class VideoCancelledError(Exception):
    """Raised when a video job is cancelled between sampled frames."""


class IsolatedByteTrack:
    """A ByteTrack session with IDs protected from Ultralytics' global counter."""

    def __init__(self, frame_rate):
        global _NEXT_TRACKER_ID

        tracker_config = IterableSimpleNamespace(
            **YAML.load(check_yaml("bytetrack.yaml"))
        )

        with _TRACKER_ID_LOCK:
            self._tracker = BYTETracker(
                args=tracker_config,
                frame_rate=max(1, int(round(frame_rate))),
            )
            BaseTrack._count = _NEXT_TRACKER_ID

    def update(self, detections, frame):
        global _NEXT_TRACKER_ID

        with _TRACKER_ID_LOCK:
            BaseTrack._count = _NEXT_TRACKER_ID
            tracks = self._tracker.update(detections, frame)
            _NEXT_TRACKER_ID = BaseTrack._count

        return tracks


class OCRObservationAggregator:
    """Accumulates frame observations and ranks plate candidates per track."""

    def __init__(self):
        self._tracks = {}

    @staticmethod
    def _clamp_score(value, scale=1.0):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return 0.0

        if not math.isfinite(value):
            return 0.0

        return min(1.0, max(0.0, value / scale))

    @classmethod
    def _observation_score(cls, observation):
        ocr_score = cls._clamp_score(
            observation["ocr_confidence"]
        )
        plate_score = cls._clamp_score(
            observation["plate_confidence"]
        )
        vehicle_score = cls._clamp_score(
            observation["vehicle_confidence"]
        )
        quality_score = cls._clamp_score(
            observation["plate_quality"],
            scale=100.0,
        )

        if (
            observation["validation_status"] == "accepted"
            and observation["format_valid"]
        ):
            validation_score = 1.0
        elif observation["format_valid"]:
            validation_score = 0.6
        else:
            validation_score = 0.0

        return (
            0.40 * ocr_score
            + 0.20 * plate_score
            + 0.15 * vehicle_score
            + 0.15 * quality_score
            + 0.10 * validation_score
        )

    def add_vehicle_observation(
        self,
        track_id,
        vehicle,
        frame_index,
        timestamp_seconds,
    ):
        track = self._tracks.setdefault(
            track_id,
            {
                "track_id": track_id,
                "vehicle_type": vehicle["vehicle_type"],
                "confidence": 0.0,
                "bbox": vehicle["bbox"],
                "observations": [],
                "candidates": {},
            },
        )
        track["vehicle_type"] = vehicle["vehicle_type"]
        track["confidence"] = max(
            track["confidence"],
            float(vehicle["confidence"]),
        )
        track["bbox"] = dict(vehicle["bbox"])

        for plate in vehicle.get("license_plates", []):
            ocr = plate.get("ocr", {})
            quality = plate.get("quality", {})
            observation = {
                "frame_index": int(frame_index),
                "timestamp_seconds": round(
                    float(timestamp_seconds),
                    3,
                ),
                "vehicle_confidence": float(vehicle["confidence"]),
                "vehicle_bbox": dict(vehicle["bbox"]),
                "plate_confidence": float(plate.get("confidence", 0.0)),
                "plate_bbox": dict(plate["bbox"]),
                "plate_quality": float(
                    quality.get("quality_score", 0.0)
                ),
                "raw_text": str(ocr.get("raw_text", "")),
                "recognized_text": str(
                    ocr.get("recognized_text", "")
                ).strip().upper(),
                "ocr_confidence": self._clamp_score(
                    ocr.get("confidence", 0.0)
                ),
                "format_valid": bool(ocr.get("format_valid", False)),
                "validation_status": str(
                    ocr.get("status", "not_processed")
                ),
                "validation_reason": str(ocr.get("reason", "")),
            }
            track["observations"].append(observation)

            recognized_text = observation["recognized_text"]
            if not recognized_text:
                continue

            candidate = track["candidates"].setdefault(
                recognized_text,
                [],
            )
            candidate.append(observation)

    def selected_plate(self, track_id):
        track = self._tracks.get(track_id)
        if not track or not track["candidates"]:
            return None

        ranked_candidates = []
        for text, observations in track["candidates"].items():
            distinct_frames = len({
                observation["frame_index"]
                for observation in observations
            })
            mean_score = sum(
                self._observation_score(observation)
                for observation in observations
            ) / len(observations)
            repetition_score = min(distinct_frames / 3.0, 1.0)
            aggregate_score = (
                0.75 * mean_score
                + 0.25 * repetition_score
            )
            best_observation = max(
                observations,
                key=lambda observation: (
                    observation["validation_status"] == "accepted",
                    observation["format_valid"],
                    self._observation_score(observation),
                    observation["ocr_confidence"],
                ),
            )
            ranked_candidates.append((
                (
                    best_observation["validation_status"] == "accepted",
                    best_observation["format_valid"],
                    distinct_frames,
                    aggregate_score,
                    best_observation["ocr_confidence"],
                ),
                {
                    "recognized_text": text,
                    "raw_text": best_observation["raw_text"],
                    "confidence": round(
                        sum(
                            observation["ocr_confidence"]
                            for observation in observations
                        ) / len(observations),
                        4,
                    ),
                    "format_valid": any(
                        observation["format_valid"]
                        for observation in observations
                    ),
                    "status": best_observation["validation_status"],
                    "reason": best_observation["validation_reason"],
                    "observation_count": len(observations),
                    "distinct_frames": distinct_frames,
                    "mean_vehicle_confidence": round(
                        sum(
                            observation["vehicle_confidence"]
                            for observation in observations
                        ) / len(observations),
                        4,
                    ),
                    "mean_plate_confidence": round(
                        sum(
                            observation["plate_confidence"]
                            for observation in observations
                        ) / len(observations),
                        4,
                    ),
                    "mean_plate_quality": round(
                        sum(
                            observation["plate_quality"]
                            for observation in observations
                        ) / len(observations),
                        2,
                    ),
                    "score": round(aggregate_score, 4),
                },
            ))

        return max(ranked_candidates, key=lambda item: item[0])[1]

    def results(self):
        vehicles = []
        for track_id, track in sorted(self._tracks.items()):
            vehicles.append({
                "track_id": track_id,
                "vehicle_type": track["vehicle_type"],
                "confidence": round(track["confidence"], 4),
                "bbox": track["bbox"],
                "selected_plate": self.selected_plate(track_id),
                "observations": track["observations"],
            })
        return vehicles


class VideoANPRPipeline:
    def __init__(
        self,
        anpr_pipeline,
        sampling_rate_fps=2.5,
        max_duration_seconds=300,
        output_codec="avc1",
        inference_lock=None,
        capture_factory=cv2.VideoCapture,
        writer_factory=cv2.VideoWriter,
        tracker_factory=IsolatedByteTrack,
    ):
        if not math.isfinite(sampling_rate_fps) or sampling_rate_fps <= 0:
            raise ValueError("sampling_rate_fps must be a positive number.")
        if not math.isfinite(max_duration_seconds) or max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds must be a positive number.")
        if output_codec != "avc1":
            raise ValueError(
                "Only browser-compatible H.264/AVC MP4 output "
                "('avc1') is supported."
            )

        self.anpr_pipeline = anpr_pipeline
        self.sampling_rate_fps = sampling_rate_fps
        self.max_duration_seconds = max_duration_seconds
        self.output_codec = output_codec
        self.inference_lock = inference_lock or threading.Lock()
        self.capture_factory = capture_factory
        self.writer_factory = writer_factory
        self.tracker_factory = tracker_factory

    def process_video(
        self,
        input_path,
        output_path,
        cancel_event=None,
        progress_callback=None,
    ):
        input_path = Path(input_path)
        output_path = Path(output_path)
        capture = self.capture_factory(str(input_path))

        if not capture.isOpened():
            capture.release()
            raise VideoProcessingError(
                "The uploaded video could not be decoded."
            )

        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames_value = float(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )
        if not math.isfinite(source_fps) or source_fps <= 0:
            capture.release()
            raise VideoProcessingError(
                "The video has invalid frame-rate metadata."
            )

        total_frames = (
            int(total_frames_value)
            if math.isfinite(total_frames_value)
            and total_frames_value > 0
            else None
        )
        if (
            total_frames is not None
            and total_frames / source_fps > self.max_duration_seconds
        ):
            capture.release()
            raise VideoProcessingError(
                "The video exceeds the configured duration limit."
            )

        sample_interval = max(
            1,
            round(source_fps / self.sampling_rate_fps),
        )
        inference_fps = source_fps / sample_interval
        output_fps = source_fps
        aggregator = OCRObservationAggregator()
        tracker = None
        writer = None
        decoded_frames = 0
        sampled_frames = 0
        output_frames = 0
        output_width = None
        output_height = None
        decode_ended_early = False
        timing_state = {
            "timestamps_supported": None,
            "last_position_msec": None,
        }
        latest_tracked_vehicles = []

        try:
            tracker = self.tracker_factory(inference_fps)
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise VideoCancelledError()

                success, frame = capture.read()
                if not success:
                    decode_ended_early = (
                        total_frames is not None
                        and decoded_frames + 1 < total_frames
                    )
                    break
                if frame is None or frame.size == 0:
                    raise VideoProcessingError(
                        "Video decoding returned an empty frame."
                    )

                self._validate_frame_timing(
                    capture,
                    source_fps,
                    decoded_frames,
                    timing_state,
                )

                if decoded_frames / source_fps >= self.max_duration_seconds:
                    raise VideoProcessingError(
                        "The video exceeds the configured duration limit."
                    )

                height, width = frame.shape[:2]
                if height <= 0 or width <= 0:
                    raise VideoProcessingError(
                        "Video frames have invalid dimensions."
                    )
                if output_width is None:
                    output_width = width
                    output_height = height
                elif (width, height) != (output_width, output_height):
                    raise VideoProcessingError(
                        "Video frame dimensions changed during processing."
                    )

                if decoded_frames % sample_interval == 0:
                    with self.inference_lock:
                        frame_result, annotated_frame = (
                            self.anpr_pipeline.process_frame(frame)
                        )

                    if (
                        annotated_frame is None
                        or annotated_frame.dtype != np.uint8
                        or annotated_frame.shape[:2]
                        != (output_height, output_width)
                    ):
                        raise VideoProcessingError(
                            "Frame processing returned invalid annotation dimensions."
                        )

                    tracked_vehicles = self._update_tracking(
                        tracker,
                        frame_result.get("vehicles", []),
                        frame,
                    )
                    timestamp = decoded_frames / source_fps

                    for vehicle in tracked_vehicles:
                        aggregator.add_vehicle_observation(
                            vehicle["track_id"],
                            vehicle,
                            decoded_frames,
                            timestamp,
                        )
                    latest_tracked_vehicles = tracked_vehicles

                    sampled_frames += 1

                if writer is None:
                    output_path.parent.mkdir(
                        parents=True,
                        exist_ok=True,
                    )
                    writer = self.writer_factory(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*self.output_codec),
                        output_fps,
                        (output_width, output_height),
                    )
                    if not writer.isOpened():
                        writer.release()
                        writer = None
                        raise VideoProcessingError(
                            "H.264 (avc1) encoding is unavailable in "
                            "this OpenCV build. Install an OpenCV build "
                            "with an H.264-capable FFmpeg backend; no "
                            "incompatible codec fallback was attempted."
                        )

                output_frame = frame.copy()
                self._annotate_tracking(
                    output_frame,
                    latest_tracked_vehicles,
                    aggregator,
                )
                writer.write(output_frame)
                output_frames += 1

                decoded_frames += 1
                if progress_callback is not None:
                    progress_callback({
                        "frames_processed": decoded_frames,
                        "total_frames": total_frames,
                        "frames_sampled": sampled_frames,
                    })

            if decoded_frames == 0 or sampled_frames == 0:
                raise VideoProcessingError(
                    "The uploaded video contains no decodable frames."
                )
            if decode_ended_early:
                raise VideoProcessingError(
                    "Video decoding ended before the reported frame count."
                )
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        self._validate_output_video(
            output_path,
            output_width,
            output_height,
            output_frames,
            output_fps,
        )

        vehicles = aggregator.results()
        return {
            "video": {
                "width": output_width,
                "height": output_height,
                "source_fps": round(source_fps, 3),
                "sampling_rate_fps": self.sampling_rate_fps,
                "inference_fps": round(inference_fps, 3),
                "output_fps": round(output_fps, 3),
                "sample_interval_frames": sample_interval,
                "duration_seconds": round(
                    decoded_frames / source_fps,
                    3,
                ),
                "frames_processed": decoded_frames,
                "frames_sampled": sampled_frames,
                "frames_written": output_frames,
            },
            "summary": {
                "vehicles_tracked": len(vehicles),
                "plates_recognized": sum(
                    vehicle["selected_plate"] is not None
                    for vehicle in vehicles
                ),
                "observations": sum(
                    len(vehicle["observations"])
                    for vehicle in vehicles
                ),
            },
            "vehicles": vehicles,
        }

    @staticmethod
    def _validate_frame_timing(
        capture,
        source_fps,
        frame_index,
        timing_state,
    ):
        try:
            position_msec = float(
                capture.get(cv2.CAP_PROP_POS_MSEC)
            )
        except (TypeError, ValueError):
            position_msec = float("nan")

        supported = timing_state["timestamps_supported"]
        if not math.isfinite(position_msec) or position_msec < 0:
            if supported:
                raise VideoProcessingError(
                    "Video presentation timestamps became invalid."
                )
            timing_state["timestamps_supported"] = False
            return

        previous_msec = timing_state["last_position_msec"]
        if frame_index == 0:
            timing_state["last_position_msec"] = position_msec
            return

        if supported is None:
            delta_msec = position_msec - previous_msec
            if delta_msec <= 0:
                timing_state["timestamps_supported"] = False
                timing_state["last_position_msec"] = position_msec
                return
            timing_state["timestamps_supported"] = True
        elif not supported:
            return
        else:
            delta_msec = position_msec - previous_msec
            if delta_msec <= 0:
                raise VideoProcessingError(
                    "Video presentation timestamps are not increasing."
                )

        expected_msec = 1000.0 / source_fps
        tolerance_msec = max(2.0, expected_msec * 0.1)
        if abs(delta_msec - expected_msec) > tolerance_msec:
            raise VideoProcessingError(
                "Variable-frame-rate video is not supported. Convert it "
                "to constant frame rate before upload."
            )
        timing_state["last_position_msec"] = position_msec

    @staticmethod
    def _update_tracking(tracker, vehicles, frame):
        height, width = frame.shape[:2]
        class_ids = {
            class_name: class_id
            for class_id, class_name
            in VehicleDetector.VEHICLE_CLASSES.items()
        }
        detection_indices = []
        rows = []
        for detection_index, vehicle in enumerate(vehicles):
            vehicle_type = vehicle.get("vehicle_type")
            if vehicle_type not in class_ids:
                continue
            detection_indices.append(detection_index)
            rows.append([
                vehicle["bbox"]["x1"],
                vehicle["bbox"]["y1"],
                vehicle["bbox"]["x2"],
                vehicle["bbox"]["y2"],
                vehicle["confidence"],
                class_ids[vehicle_type],
            ])
        boxes = Boxes(
            np.asarray(rows, dtype=np.float32).reshape(-1, 6),
            orig_shape=(height, width),
        )
        track_rows = tracker.update(boxes, frame)
        detection_index_by_tracker_index = {
            tracker_index: detection_index
            for tracker_index, detection_index
            in enumerate(detection_indices)
        }
        tracked_by_detection = {
            detection_index_by_tracker_index[int(row[-1])]: int(row[4])
            for row in track_rows
            if (
                len(row) >= 8
                and int(row[-1]) in detection_index_by_tracker_index
            )
        }

        tracked_vehicles = []
        for detection_index, vehicle in enumerate(vehicles):
            track_id = tracked_by_detection.get(detection_index)
            if track_id is None:
                continue
            vehicle["track_id"] = track_id
            tracked_vehicles.append(vehicle)

        return tracked_vehicles

    @staticmethod
    def _annotate_tracking(frame, vehicles, aggregator):
        frame_height, frame_width = frame.shape[:2]
        height = frame.shape[0]
        for vehicle in vehicles:
            bbox = vehicle["bbox"]
            x1 = max(0, min(int(bbox["x1"]), frame_width - 1))
            y1 = max(0, min(int(bbox["y1"]), frame_height - 1))
            x2 = max(0, min(int(bbox["x2"]), frame_width - 1))
            y2 = max(0, min(int(bbox["y2"]), frame_height - 1))
            if x2 <= x1 or y2 <= y1:
                continue

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3,
            )
            selected_plate = aggregator.selected_plate(
                vehicle["track_id"]
            )
            plate_text = (
                selected_plate["recognized_text"]
                if selected_plate
                else "Plate pending"
            )
            vehicle_label = (
                f'ID {vehicle["track_id"]} '
                f'{vehicle["vehicle_type"]} '
                f'{plate_text}'
            )
            cv2.putText(
                frame,
                vehicle_label,
                (x1, max(18, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            for plate in vehicle.get("license_plates", []):
                plate_bbox = plate["bbox"]
                plate_x1 = max(
                    0,
                    min(int(plate_bbox["x1"]), frame_width - 1),
                )
                plate_y1 = max(
                    0,
                    min(int(plate_bbox["y1"]), frame_height - 1),
                )
                plate_x2 = max(
                    0,
                    min(int(plate_bbox["x2"]), frame_width - 1),
                )
                plate_y2 = max(
                    0,
                    min(int(plate_bbox["y2"]), frame_height - 1),
                )
                if plate_x2 <= plate_x1 or plate_y2 <= plate_y1:
                    continue
                cv2.rectangle(
                    frame,
                    (plate_x1, plate_y1),
                    (plate_x2, plate_y2),
                    (255, 0, 0),
                    3,
                )
                label_y = min(
                    height - 5,
                    max(15, plate_y1 - 5),
                )
                cv2.putText(
                    frame,
                    plate_text,
                    (
                        plate_x1,
                        label_y,
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

    def _validate_output_video(
        self,
        output_path,
        expected_width,
        expected_height,
        expected_frames,
        expected_fps,
    ):
        if not output_path.is_file() or output_path.stat().st_size <= 0:
            raise VideoProcessingError(
                "The annotated video could not be encoded."
            )
        if output_path.suffix.lower() != ".mp4":
            raise VideoProcessingError(
                "The annotated output must use the MP4 container."
            )

        with output_path.open("rb") as source:
            mp4_header = source.read(12)
        if len(mp4_header) < 12 or mp4_header[4:8] != b"ftyp":
            raise VideoProcessingError(
                "The annotated output is not a valid MP4 container."
            )

        capture = self.capture_factory(str(output_path))
        if not capture.isOpened():
            capture.release()
            raise VideoProcessingError(
                "The annotated video could not be reopened."
            )

        fourcc_value = int(capture.get(cv2.CAP_PROP_FOURCC))
        actual_fourcc = "".join(
            chr((fourcc_value >> (8 * index)) & 0xFF)
            for index in range(4)
        ).lower()
        if actual_fourcc not in H264_MP4_FOURCCS:
            capture.release()
            raise VideoProcessingError(
                "The annotated MP4 is not encoded as browser-compatible "
                f"H.264/AVC (detected {actual_fourcc or 'unknown'})."
            )

        actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if (
            not math.isfinite(actual_fps)
            or abs(actual_fps - expected_fps)
            > max(0.01, expected_fps * 0.001)
        ):
            capture.release()
            raise VideoProcessingError(
                "The annotated video FPS does not match the source video."
            )

        decoded_output_frames = 0
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                if (
                    frame is None
                    or frame.size == 0
                    or frame.shape[:2]
                    != (expected_height, expected_width)
                ):
                    raise VideoProcessingError(
                        "The annotated video has invalid frame dimensions."
                    )
                decoded_output_frames += 1
        finally:
            capture.release()

        if decoded_output_frames != expected_frames:
            raise VideoProcessingError(
                "The annotated video failed frame-count validation."
            )
