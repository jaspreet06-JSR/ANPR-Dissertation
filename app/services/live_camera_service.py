from collections import deque
from dataclasses import dataclass, field
from io import BytesIO
import math
import os
import threading
import time
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.pipeline.video_anpr_pipeline import (
    IsolatedByteTrack,
    VideoANPRPipeline,
)


@dataclass(frozen=True)
class LiveCameraSettings:
    sampling_rate_fps: float = 2.0
    plate_confidence_threshold: float = 0.60
    max_frame_bytes: int = 2 * 1024 * 1024
    max_frame_width: int = 640
    max_frame_height: int = 480
    max_sessions: int = 2
    max_tracks_per_session: int = 64
    track_ttl_frames: int = 60

    def __post_init__(self):
        if (
            not math.isfinite(self.sampling_rate_fps)
            or self.sampling_rate_fps <= 0
        ):
            raise ValueError(
                "sampling_rate_fps must be a positive number."
            )
        if (
            not math.isfinite(self.plate_confidence_threshold)
            or not 0.0 <= self.plate_confidence_threshold <= 1.0
        ):
            raise ValueError(
                "plate_confidence_threshold must be between 0 and 1."
            )
        if self.max_frame_bytes <= 0:
            raise ValueError("max_frame_bytes must be positive.")
        if self.max_frame_width <= 0 or self.max_frame_height <= 0:
            raise ValueError("Maximum frame dimensions must be positive.")
        if not 1 <= self.max_sessions <= 8:
            raise ValueError("max_sessions must be between 1 and 8.")
        if self.max_tracks_per_session <= 0:
            raise ValueError("max_tracks_per_session must be positive.")
        if self.track_ttl_frames <= 0:
            raise ValueError("track_ttl_frames must be positive.")

    @classmethod
    def from_environment(cls):
        return cls(
            sampling_rate_fps=float(
                os.getenv("ANPR_LIVE_SAMPLING_RATE_FPS", "2.0")
            ),
            plate_confidence_threshold=float(
                os.getenv("ANPR_LIVE_PLATE_CONFIDENCE", "0.60")
            ),
            max_frame_bytes=int(
                os.getenv(
                    "ANPR_LIVE_MAX_FRAME_BYTES",
                    str(2 * 1024 * 1024),
                )
            ),
            max_frame_width=int(
                os.getenv("ANPR_LIVE_FRAME_WIDTH", "640")
            ),
            max_frame_height=int(
                os.getenv("ANPR_LIVE_FRAME_HEIGHT", "480")
            ),
            max_sessions=int(
                os.getenv("ANPR_LIVE_MAX_SESSIONS", "2")
            ),
            max_tracks_per_session=int(
                os.getenv("ANPR_LIVE_MAX_TRACKS", "64")
            ),
            track_ttl_frames=int(
                os.getenv("ANPR_LIVE_TRACK_TTL_FRAMES", "60")
            ),
        )


class LiveCameraCapacityError(Exception):
    pass


@dataclass
class LiveCameraSession:
    session_id: str
    tracker: object
    created_at: float = field(default_factory=time.monotonic)
    received_frames: int = 0
    sampled_frames: int = 0
    last_inference_at: float = 0.0
    last_completed_at: float = 0.0
    completion_intervals: deque = field(
        default_factory=lambda: deque(maxlen=10)
    )
    tracks: dict = field(default_factory=dict)


class LiveCameraService:
    MAX_RETAINED_OBSERVATIONS_PER_TRACK = 20
    MIN_ACCEPTED_OBSERVATIONS = 2

    def __init__(
        self,
        anpr_pipeline,
        settings=None,
        inference_lock=None,
        tracker_factory=IsolatedByteTrack,
    ):
        self.settings = settings or LiveCameraSettings.from_environment()
        self.anpr_pipeline = anpr_pipeline
        self.inference_lock = (
            inference_lock
            or getattr(anpr_pipeline, "inference_lock", None)
            or threading.RLock()
        )
        self.tracker_factory = tracker_factory
        self._lock = threading.RLock()
        self._sessions = {}

    def create_session(self):
        with self._lock:
            if len(self._sessions) >= self.settings.max_sessions:
                raise LiveCameraCapacityError(
                    "Live camera session capacity is full."
                )

            session_id = uuid4().hex
            session = LiveCameraSession(
                session_id=session_id,
                tracker=self.tracker_factory(
                    self.settings.sampling_rate_fps
                ),
            )
            self._sessions[session_id] = session
            return session

    def close_session(self, session_id):
        with self._lock:
            session = self._sessions.pop(session_id, None)
            if session is not None:
                session.tracks.clear()
                session.completion_intervals.clear()

    def close_all(self):
        with self._lock:
            sessions = tuple(self._sessions.values())
            self._sessions.clear()
            for session in sessions:
                session.tracks.clear()
                session.completion_intervals.clear()

    def session_count(self):
        with self._lock:
            return len(self._sessions)

    def session_started_message(self, session):
        return {
            "type": "session_started",
            "session_id": session.session_id,
            "sampling_rate_fps": self.settings.sampling_rate_fps,
            "max_frame_width": self.settings.max_frame_width,
            "max_frame_height": self.settings.max_frame_height,
            "max_frame_bytes": self.settings.max_frame_bytes,
        }

    def process_jpeg(self, session_id, jpeg_bytes):
        session = self._get_session(session_id)
        with self._lock:
            session.received_frames += 1
            frame_id = session.received_frames

        if not isinstance(jpeg_bytes, (bytes, bytearray)):
            return self._frame_error(
                frame_id,
                "invalid_frame",
                "Frame payload must be binary JPEG data.",
            )
        if not jpeg_bytes:
            return self._frame_error(
                frame_id,
                "invalid_frame",
                "Frame payload is empty.",
            )
        if len(jpeg_bytes) > self.settings.max_frame_bytes:
            return self._frame_error(
                frame_id,
                "frame_too_large",
                "Frame exceeds the configured size limit.",
            )

        try:
            with Image.open(BytesIO(bytes(jpeg_bytes))) as image:
                if image.format != "JPEG":
                    return self._frame_error(
                        frame_id,
                        "invalid_jpeg",
                        "Frame payload must be JPEG encoded.",
                    )
                width, height = image.size
        except (
            Image.DecompressionBombError,
            OSError,
            UnidentifiedImageError,
        ):
            return self._frame_error(
                frame_id,
                "invalid_jpeg",
                "Frame payload could not be decoded as JPEG.",
            )

        if (
            width <= 0
            or height <= 0
            or width > self.settings.max_frame_width
            or height > self.settings.max_frame_height
        ):
            return self._frame_error(
                frame_id,
                "frame_dimensions_exceeded",
                "Frame dimensions exceed the configured limits.",
            )

        encoded = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            return self._frame_error(
                frame_id,
                "invalid_jpeg",
                "Frame payload could not be decoded as JPEG.",
            )

        height, width = frame.shape[:2]
        if (
            width > self.settings.max_frame_width
            or height > self.settings.max_frame_height
        ):
            return self._frame_error(
                frame_id,
                "frame_dimensions_exceeded",
                "Frame dimensions exceed the configured limits.",
            )

        if not self.inference_lock.acquire(blocking=False):
            return {
                "type": "frame_skipped",
                "frame_id": frame_id,
                "reason": "inference_busy",
            }

        try:
            with self._lock:
                if self._sessions.get(session_id) is not session:
                    return self._frame_error(
                        frame_id,
                        "session_closed",
                        "Live camera session is no longer active.",
                    )

                now = time.monotonic()
                minimum_interval = 1.0 / self.settings.sampling_rate_fps
                if (
                    session.last_inference_at
                    and now - session.last_inference_at < minimum_interval
                ):
                    return {
                        "type": "frame_skipped",
                        "frame_id": frame_id,
                        "reason": "sampling_rate",
                    }

                session.last_inference_at = now
                session.sampled_frames += 1
                sampled_frame = session.sampled_frames

            inference_started = time.perf_counter()
            live_processor = getattr(
                self.anpr_pipeline,
                "process_live_frame",
                None,
            )
            if callable(live_processor):
                frame_result, _annotated_frame = live_processor(
                    frame,
                    plate_confidence_threshold=(
                        self.settings.plate_confidence_threshold
                    ),
                )
            else:
                frame_result, _annotated_frame = (
                    self.anpr_pipeline.process_frame(frame)
                )
            inference_latency_ms = (
                time.perf_counter() - inference_started
            ) * 1000
            tracked_vehicles = VideoANPRPipeline._update_tracking(
                session.tracker,
                frame_result.get("vehicles", []),
                frame,
            )
            current_vehicles = self._update_session_tracks(
                session,
                tracked_vehicles,
                sampled_frame,
            )

            completed_at = time.monotonic()
            with self._lock:
                if session.last_completed_at:
                    session.completion_intervals.append(
                        completed_at - session.last_completed_at
                    )
                session.last_completed_at = completed_at
                processing_fps = self._processing_fps(session)
                recognitions = self._recognition_summaries(
                    session,
                    sampled_frame,
                )

            return {
                "type": "frame_result",
                "frame_id": frame_id,
                "inference_latency_ms": round(inference_latency_ms, 2),
                "processing_fps": processing_fps,
                "frame": {"width": width, "height": height},
                "summary": {
                    "vehicles_detected": len(current_vehicles),
                    "active_tracks": len(recognitions),
                    "plate_observations": sum(
                        len(vehicle["license_plates"])
                        for vehicle in current_vehicles
                    ),
                    "recognized_tracks": sum(
                        recognition["selected_plate"] is not None
                        for recognition in recognitions
                    ),
                },
                "vehicles": current_vehicles,
                "recognitions": recognitions,
            }
        finally:
            self.inference_lock.release()

    def _get_session(self, session_id):
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError("Live camera session not found.")
            return session

    @staticmethod
    def _frame_error(frame_id, code, message):
        return {
            "type": "frame_error",
            "frame_id": frame_id,
            "code": code,
            "message": message,
        }

    @staticmethod
    def _candidate_score(candidate):
        return (
            candidate["accepted_observations"]
            >= LiveCameraService.MIN_ACCEPTED_OBSERVATIONS,
            candidate["format_valid"],
            candidate["observations"],
            candidate["confidence"],
            candidate["plate_confidence"],
        )

    def _update_session_tracks(
        self,
        session,
        tracked_vehicles,
        sampled_frame,
    ):
        current_vehicles = []
        for vehicle in tracked_vehicles:
            track_id = int(vehicle["track_id"])
            track = session.tracks.setdefault(
                track_id,
                {
                    "track_id": track_id,
                    "vehicle_type": vehicle["vehicle_type"],
                    "confidence": 0.0,
                    "bbox": {},
                    "last_seen_frame": sampled_frame,
                    "observation_count": 0,
                    "candidates": {},
                    "observations": [],
                },
            )
            track["vehicle_type"] = vehicle["vehicle_type"]
            track["confidence"] = max(
                track["confidence"],
                float(vehicle["confidence"]),
            )
            track["bbox"] = dict(vehicle["bbox"])
            track["last_seen_frame"] = sampled_frame

            current_plates = []
            for plate in vehicle.get("license_plates", []):
                ocr = plate.get("ocr", {})
                recognized_text = str(
                    ocr.get("recognized_text", "")
                ).strip().upper()
                confidence = self._finite_score(
                    ocr.get("confidence", 0.0)
                )
                plate_confidence = self._finite_score(
                    plate.get("confidence", 0.0)
                )
                validation_status = str(
                    ocr.get("status", "not_processed")
                )
                format_valid = bool(
                    ocr.get("format_valid", False)
                )
                raw_text = str(ocr.get("raw_text", ""))
                quality_score = self._finite_score(
                    plate.get("quality", {}).get("quality_score", 0.0),
                    scale=100.0,
                )
                current_plates.append({
                    "bbox": dict(plate["bbox"]),
                    "confidence": plate_confidence,
                    "raw_text": raw_text,
                    "recognized_text": recognized_text,
                    "ocr_confidence": confidence,
                    "validation_status": validation_status,
                    "format_valid": format_valid,
                    "reason": str(ocr.get("reason", "")),
                    "quality_score": round(quality_score * 100.0, 2),
                    "ocr_candidates": [
                        dict(candidate)
                        for candidate in ocr.get("candidates", [])
                    ],
                })
                track["observation_count"] += 1
                track["observations"].append({
                    "frame_id": sampled_frame,
                    "bbox": dict(plate["bbox"]),
                    "raw_text": raw_text,
                    "recognized_text": recognized_text,
                    "ocr_confidence": confidence,
                    "plate_confidence": plate_confidence,
                    "vehicle_confidence": self._finite_score(
                        vehicle["confidence"]
                    ),
                    "quality_score": round(quality_score * 100.0, 2),
                    "validation_status": validation_status,
                    "format_valid": format_valid,
                    "reason": str(ocr.get("reason", "")),
                })
                del track["observations"][
                    : -self.MAX_RETAINED_OBSERVATIONS_PER_TRACK
                ]

                if recognized_text:
                    self._add_candidate(
                        track,
                        recognized_text,
                        raw_text,
                        confidence,
                        plate_confidence,
                        validation_status,
                        format_valid,
                        str(ocr.get("reason", "")),
                        sampled_frame,
                    )

            current_vehicles.append({
                "track_id": track_id,
                "vehicle_type": vehicle["vehicle_type"],
                "confidence": float(vehicle["confidence"]),
                "bbox": dict(vehicle["bbox"]),
                "license_plates": current_plates,
                "selected_plate": self._selected_plate(track),
            })

        stale_track_ids = [
            track_id
            for track_id, track in session.tracks.items()
            if sampled_frame - track["last_seen_frame"]
            > self.settings.track_ttl_frames
        ]
        for track_id in stale_track_ids:
            del session.tracks[track_id]

        while len(session.tracks) > self.settings.max_tracks_per_session:
            oldest_track_id = min(
                session.tracks,
                key=lambda track_id: (
                    session.tracks[track_id]["last_seen_frame"],
                    track_id,
                ),
            )
            del session.tracks[oldest_track_id]

        return current_vehicles

    @staticmethod
    def _finite_score(value, scale=1.0):
        try:
            score = float(value) / scale
        except (TypeError, ValueError):
            return 0.0
        return min(1.0, max(0.0, score)) if math.isfinite(score) else 0.0

    def _add_candidate(
        self,
        track,
        text,
        raw_text,
        confidence,
        plate_confidence,
        validation_status,
        format_valid,
        reason,
        sampled_frame,
    ):
        candidates = track["candidates"]
        candidate = candidates.get(text)
        if candidate is None:
            if len(candidates) >= 8:
                lowest_text = min(
                    candidates,
                    key=lambda key: self._candidate_score(
                        candidates[key]
                    ),
                )
                del candidates[lowest_text]
            candidate = {
                "recognized_text": text,
                "raw_text": raw_text,
                "observations": 0,
                "accepted_observations": 0,
                "confidence_total": 0.0,
                "confidence": 0.0,
                "plate_confidence": 0.0,
                "validation_status": validation_status,
                "format_valid": format_valid,
                "reason": reason,
                "last_seen_frame": -1,
            }
            candidates[text] = candidate

        if candidate["last_seen_frame"] != sampled_frame:
            candidate["observations"] += 1
            if validation_status == "accepted" and format_valid:
                candidate["accepted_observations"] += 1
            candidate["confidence_total"] += confidence
            candidate["confidence"] = (
                candidate["confidence_total"]
                / candidate["observations"]
            )
            candidate["plate_confidence"] = max(
                candidate["plate_confidence"],
                plate_confidence,
            )
            candidate["last_seen_frame"] = sampled_frame
            candidate["raw_text"] = raw_text

        if validation_status == "accepted":
            candidate["validation_status"] = "accepted"
        elif (
            validation_status == "review_required"
            and candidate["validation_status"] != "accepted"
        ):
            candidate["validation_status"] = "review_required"
        candidate["format_valid"] = (
            candidate["format_valid"] or format_valid
        )
        if validation_status == "accepted":
            candidate["reason"] = (
                reason
                if candidate["accepted_observations"]
                >= self.MIN_ACCEPTED_OBSERVATIONS
                else "awaiting_repeated_accepted_observation"
            )
        elif not candidate["reason"]:
            candidate["reason"] = str(
                validation_status
            )

    def _selected_plate(self, track):
        if not track["candidates"]:
            return None
        candidate = max(
            track["candidates"].values(),
            key=self._candidate_score,
        )
        return {
            "recognized_text": candidate["recognized_text"],
            "raw_text": candidate["raw_text"],
            "confidence": round(candidate["confidence"], 4),
            "validation_status": (
                "accepted"
                if candidate["accepted_observations"]
                >= self.MIN_ACCEPTED_OBSERVATIONS
                else "review_required"
            ),
            "format_valid": candidate["format_valid"],
            "observation_count": candidate["observations"],
            "accepted_observation_count": candidate[
                "accepted_observations"
            ],
            "reason": (
                (
                    candidate["reason"]
                    if candidate["accepted_observations"]
                    >= self.MIN_ACCEPTED_OBSERVATIONS
                    else "awaiting_repeated_accepted_observation"
                )
            ),
        }

    def _recognition_summaries(self, session, sampled_frame):
        recognitions = []
        for track in session.tracks.values():
            if (
                sampled_frame - track["last_seen_frame"]
                > self.settings.track_ttl_frames
            ):
                continue
            recognitions.append({
                "track_id": track["track_id"],
                "vehicle_type": track["vehicle_type"],
                "confidence": round(track["confidence"], 4),
                "bbox": dict(track["bbox"]),
                "selected_plate": self._selected_plate(track),
                "observation_count": track["observation_count"],
                "last_seen_frame": track["last_seen_frame"],
                "observations": [
                    dict(observation)
                    for observation in track["observations"]
                ],
            })
        return sorted(
            recognitions,
            key=lambda recognition: recognition["track_id"],
        )

    @staticmethod
    def _processing_fps(session):
        intervals = tuple(session.completion_intervals)
        if not intervals:
            return 0.0
        average_interval = sum(intervals) / len(intervals)
        return round(1.0 / average_interval, 2) if average_interval else 0.0
