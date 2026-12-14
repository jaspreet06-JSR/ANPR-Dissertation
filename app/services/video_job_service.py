from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from uuid import uuid4

import cv2

from app.pipeline.video_anpr_pipeline import (
    VideoANPRPipeline,
    VideoCancelledError,
    VideoProcessingError,
)


LOGGER = logging.getLogger(__name__)
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
UPLOAD_CHUNK_SIZE = 1024 * 1024

VIDEO_MIME_TYPES = {
    ".mp4": {"video/mp4"},
    ".avi": {"video/x-msvideo", "video/avi"},
}


@dataclass(frozen=True)
class VideoJobSettings:
    max_upload_bytes: int = 200 * 1024 * 1024
    max_duration_seconds: float = 300.0
    sampling_rate_fps: float = 2.5
    max_concurrent_jobs: int = 1
    output_codec: str = "avc1"

    def __post_init__(self):
        if self.max_upload_bytes <= 0:
            raise ValueError("max_upload_bytes must be positive.")
        if (
            not math.isfinite(self.max_duration_seconds)
            or self.max_duration_seconds <= 0
        ):
            raise ValueError(
                "max_duration_seconds must be a positive number."
            )
        if (
            not math.isfinite(self.sampling_rate_fps)
            or self.sampling_rate_fps <= 0
        ):
            raise ValueError(
                "sampling_rate_fps must be a positive number."
            )
        if not 1 <= self.max_concurrent_jobs <= 8:
            raise ValueError(
                "max_concurrent_jobs must be between 1 and 8."
            )
        if self.output_codec != "avc1":
            raise ValueError(
                "Only browser-compatible H.264/AVC MP4 output "
                "('avc1') is supported."
            )

    @classmethod
    def from_environment(cls):
        return cls(
            max_upload_bytes=int(
                os.getenv(
                    "ANPR_VIDEO_MAX_UPLOAD_BYTES",
                    str(200 * 1024 * 1024),
                )
            ),
            max_duration_seconds=float(
                os.getenv(
                    "ANPR_VIDEO_MAX_DURATION_SECONDS",
                    "300",
                )
            ),
            sampling_rate_fps=float(
                os.getenv(
                    "ANPR_VIDEO_SAMPLING_RATE_FPS",
                    "2.5",
                )
            ),
            max_concurrent_jobs=int(
                os.getenv(
                    "ANPR_VIDEO_MAX_CONCURRENT_JOBS",
                    "1",
                )
            ),
            output_codec=os.getenv(
                "ANPR_VIDEO_OUTPUT_CODEC",
                "avc1",
            ).strip().lower(),
        )


class VideoInputError(Exception):
    def __init__(self, detail, status_code=422):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


class VideoJobNotFound(Exception):
    pass


class VideoJobConflict(Exception):
    pass


@dataclass
class VideoJob:
    job_id: str
    status: str
    created_at: str
    updated_at: str
    progress: dict = field(default_factory=lambda: {
        "frames_processed": 0,
        "total_frames": None,
        "frames_sampled": 0,
        "percent": 0.0,
    })
    error: str = None
    result: dict = None
    cancel_event: threading.Event = field(
        default_factory=threading.Event
    )
    upload_path: Path = None
    temporary_directory: tempfile.TemporaryDirectory = None
    future: Future = None
    slot_reserved: bool = True
    last_progress_persisted: float = 0.0


class VideoJobService:
    def __init__(
        self,
        anpr_pipeline,
        settings=None,
        storage_root=None,
        video_pipeline=None,
        capture_factory=cv2.VideoCapture,
    ):
        self.settings = settings or VideoJobSettings.from_environment()

        project_root = Path(__file__).resolve().parents[2]
        self.storage_root = (
            Path(storage_root)
            if storage_root is not None
            else project_root / "data"
        )
        self.work_dir = self.storage_root / "video_work"
        self.results_dir = self.storage_root / "video_results"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._inference_lock = (
            getattr(anpr_pipeline, "inference_lock", None)
            or threading.RLock()
        )
        self._capacity = threading.BoundedSemaphore(
            self.settings.max_concurrent_jobs
        )
        self._executor = ThreadPoolExecutor(
            max_workers=self.settings.max_concurrent_jobs,
            thread_name_prefix="anpr-video",
        )
        self._capture_factory = capture_factory
        self._video_pipeline = video_pipeline or VideoANPRPipeline(
            anpr_pipeline,
            sampling_rate_fps=self.settings.sampling_rate_fps,
            max_duration_seconds=self.settings.max_duration_seconds,
            output_codec=self.settings.output_codec,
            inference_lock=self._inference_lock,
            capture_factory=capture_factory,
        )
        self._jobs = {}
        self._load_persisted_jobs()

    async def submit_upload(self, upload):
        filename = upload.filename or ""
        extension = Path(filename).suffix.lower()
        if extension not in VIDEO_MIME_TYPES:
            raise VideoInputError(
                "Unsupported video format. Use MP4 or AVI.",
                status_code=415,
            )

        content_type = (
            (upload.content_type or "")
            .split(";", 1)[0]
            .strip()
            .lower()
        )
        if content_type not in VIDEO_MIME_TYPES[extension]:
            raise VideoInputError(
                "Video MIME type does not match the file extension.",
                status_code=415,
            )

        if not self._capacity.acquire(blocking=False):
            raise VideoInputError(
                "Video processing capacity is currently full.",
                status_code=429,
            )

        job_id = uuid4().hex
        temporary_directory = None
        submitted = False

        try:
            temporary_directory = tempfile.TemporaryDirectory(
                prefix=f"{job_id}-",
                dir=self.work_dir,
            )
            upload_path = (
                Path(temporary_directory.name)
                / f"source{extension}"
            )
            total_bytes = 0
            with upload_path.open("wb") as destination:
                while True:
                    chunk = await upload.read(UPLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > self.settings.max_upload_bytes:
                        raise VideoInputError(
                            "Video exceeds the configured upload-size limit.",
                            status_code=413,
                        )
                    destination.write(chunk)

            if total_bytes == 0:
                raise VideoInputError("Uploaded video is empty.")

            metadata = self._inspect_video(upload_path)
            if (
                metadata["duration_seconds"] is not None
                and metadata["duration_seconds"]
                > self.settings.max_duration_seconds
            ):
                raise VideoInputError(
                    "Video exceeds the configured duration limit."
                )

            now = self._now()
            job = VideoJob(
                job_id=job_id,
                status="queued",
                created_at=now,
                updated_at=now,
                progress={
                    "frames_processed": 0,
                    "total_frames": metadata["total_frames"],
                    "frames_sampled": 0,
                    "percent": 0.0,
                },
                upload_path=upload_path,
                temporary_directory=temporary_directory,
            )

            with self._lock:
                self._jobs[job_id] = job
                self._persist_job(job)
                try:
                    job.future = self._executor.submit(
                        self._run_job,
                        job_id,
                    )
                except RuntimeError as error:
                    job.status = "failed"
                    job.error = "Video processing service is unavailable."
                    job.updated_at = self._now()
                    self._persist_job(job)
                    raise VideoInputError(
                        "Video processing service is unavailable.",
                        status_code=503,
                    ) from error
                submitted = True

            return self._public_job(job)
        finally:
            if not submitted:
                if temporary_directory is not None:
                    temporary_directory.cleanup()
                self._capacity.release()

    def get_status(self, job_id):
        job = self._get_job(job_id)
        with self._lock:
            return self._public_job(job)

    def get_result(self, job_id):
        job = self._get_job(job_id)
        with self._lock:
            if job.status != "completed" or job.result is None:
                raise VideoJobConflict(
                    "Video results are available only after completion."
                )
            return dict(job.result)

    def get_video_path(self, job_id):
        job = self._get_job(job_id)
        with self._lock:
            if job.status != "completed":
                raise VideoJobConflict(
                    "Annotated video is available only after completion."
                )
            output_path = self._output_path(job_id)
            if not output_path.is_file():
                raise VideoJobConflict(
                    "The completed video output is unavailable."
                )
            return output_path

    def cancel_job(self, job_id):
        job = self._get_job(job_id)
        with self._lock:
            if job.status in {"completed", "failed", "cancelled"}:
                return self._public_job(job)

            job.cancel_event.set()
            if job.future is not None and job.future.cancel():
                job.status = "cancelled"
                job.updated_at = self._now()
                job.error = None
                self._remove_output(job_id)
                self._cleanup_temporary_directory(job)
                self._release_capacity(job)
            else:
                job.status = "cancelling"
                job.updated_at = self._now()
            self._persist_job(job)
            return self._public_job(job)

    def shutdown(self):
        with self._lock:
            active_ids = [
                job_id
                for job_id, job in self._jobs.items()
                if job.status in {"queued", "processing", "cancelling"}
            ]
        for job_id in active_ids:
            try:
                self.cancel_job(job_id)
            except VideoJobNotFound:
                LOGGER.exception("Unable to cancel video job during shutdown.")
        self._executor.shutdown(wait=True, cancel_futures=False)

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def _inspect_video(self, path):
        capture = self._capture_factory(str(path))
        try:
            if not capture.isOpened():
                raise VideoInputError(
                    "Uploaded file is not a readable supported video."
                )

            success, frame = capture.read()
            if (
                not success
                or frame is None
                or frame.size == 0
                or frame.ndim < 2
                or frame.shape[0] <= 0
                or frame.shape[1] <= 0
            ):
                raise VideoInputError(
                    "Uploaded video contains no decodable frames."
                )

            fps = float(capture.get(cv2.CAP_PROP_FPS))
            frame_count = float(
                capture.get(cv2.CAP_PROP_FRAME_COUNT)
            )
            if not math.isfinite(fps) or fps <= 0:
                raise VideoInputError(
                    "Video frame-rate metadata is invalid."
                )

            total_frames = (
                int(frame_count)
                if math.isfinite(frame_count) and frame_count > 0
                else None
            )
            duration_seconds = (
                total_frames / fps
                if total_frames is not None
                else None
            )
            return {
                "fps": fps,
                "total_frames": total_frames,
                "duration_seconds": duration_seconds,
            }
        finally:
            capture.release()

    def _run_job(self, job_id):
        job = self._get_job(job_id)
        temporary_output = (
            Path(job.temporary_directory.name)
            / "annotated.mp4"
        )

        try:
            with self._lock:
                if job.cancel_event.is_set():
                    raise VideoCancelledError()
                job.status = "processing"
                job.updated_at = self._now()
                self._persist_job(job)

            result = self._video_pipeline.process_video(
                job.upload_path,
                temporary_output,
                cancel_event=job.cancel_event,
                progress_callback=lambda progress: self._update_progress(
                    job_id,
                    progress,
                ),
            )

            if job.cancel_event.is_set():
                raise VideoCancelledError()
            if (
                not temporary_output.is_file()
                or temporary_output.stat().st_size <= 0
            ):
                raise VideoProcessingError(
                    "Video processor produced no validated output."
                )

            final_video = self._output_path(job_id)
            os.replace(temporary_output, final_video)

            with self._lock:
                job.result = {
                    "job_id": job_id,
                    **result,
                }
                job.status = "completed"
                job.error = None
                job.updated_at = self._now()
                job.progress["percent"] = 100.0
                self._persist_job(job)

        except VideoCancelledError:
            with self._lock:
                job.status = "cancelled"
                job.error = None
                job.updated_at = self._now()
                self._remove_output(job_id)
                self._persist_job(job)
        except VideoProcessingError as error:
            self._fail_job(job, str(error))
        except Exception:
            LOGGER.exception("Video job %s failed.", job_id)
            self._fail_job(
                job,
                "Video processing failed due to an internal error.",
            )
        finally:
            self._cleanup_temporary_directory(job)
            self._release_capacity(job)

    def _fail_job(self, job, message):
        with self._lock:
            job.status = "failed"
            job.error = message
            job.updated_at = self._now()
            job.result = None
            self._remove_output(job.job_id)
            self._persist_job(job)

    def _update_progress(self, job_id, progress):
        job = self._get_job(job_id)
        now = self._now()
        with self._lock:
            processed = int(progress.get("frames_processed", 0))
            total = progress.get("total_frames")
            sampled = int(progress.get("frames_sampled", 0))
            percent = (
                min(99.9, 100.0 * processed / total)
                if total
                else 0.0
            )
            job.progress = {
                "frames_processed": processed,
                "total_frames": int(total) if total else None,
                "frames_sampled": sampled,
                "percent": round(percent, 1),
            }
            job.updated_at = now

            monotonic_now = time.monotonic()
            if (
                job.last_progress_persisted == 0
                or monotonic_now - job.last_progress_persisted >= 1.0
            ):
                self._persist_job(job)
                job.last_progress_persisted = monotonic_now

    def _get_job(self, job_id):
        if not JOB_ID_PATTERN.fullmatch(job_id or ""):
            raise VideoJobNotFound(job_id)

        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                return job

            metadata_path = self._metadata_path(job_id)
            if not metadata_path.is_file():
                raise VideoJobNotFound(job_id)

            try:
                with metadata_path.open(
                    "r",
                    encoding="utf-8",
                ) as source:
                    stored = json.load(source)
            except (OSError, json.JSONDecodeError) as error:
                raise VideoJobNotFound(job_id) from error

            if stored.get("job_id") != job_id:
                raise VideoJobNotFound(job_id)

            job = VideoJob(
                job_id=job_id,
                status=stored.get("status", "failed"),
                created_at=stored.get("created_at", self._now()),
                updated_at=stored.get("updated_at", self._now()),
                progress=stored.get("progress", {}),
                error=stored.get("error"),
                result=stored.get("result"),
                slot_reserved=False,
            )
            if job.status == "completed" and not self._output_path(job_id).is_file():
                raise VideoJobConflict(
                    "The completed video output is unavailable."
                )
            self._jobs[job_id] = job
            return job

    def _public_job(self, job):
        result = {
            "job_id": job.job_id,
            "status": job.status,
            "progress": dict(job.progress),
            "created_at": job.created_at,
            "updated_at": job.updated_at,
            "status_url": f"/api/video/jobs/{job.job_id}",
        }
        if job.error:
            result["error"] = job.error
        if job.status == "completed":
            result["results_url"] = (
                f"/api/video/jobs/{job.job_id}/results"
            )
            result["video_url"] = (
                f"/api/video/jobs/{job.job_id}/video"
            )
        return result

    def _persist_job(self, job):
        metadata_path = self._metadata_path(job.job_id)
        temporary_path = metadata_path.with_suffix(".json.tmp")
        payload = {
            "job_id": job.job_id,
            "status": job.status,
            "created_at": job.created_at,
            "updated_at": job.updated_at,
            "progress": job.progress,
            "error": job.error,
            "result": job.result,
        }
        try:
            with temporary_path.open(
                "w",
                encoding="utf-8",
            ) as destination:
                json.dump(payload, destination, indent=2)
            os.replace(temporary_path, metadata_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def _load_persisted_jobs(self):
        for metadata_path in self.results_dir.glob("*.json"):
            job_id = metadata_path.stem
            if not JOB_ID_PATTERN.fullmatch(job_id):
                continue
            try:
                with metadata_path.open(
                    "r",
                    encoding="utf-8",
                ) as source:
                    stored = json.load(source)
            except (OSError, json.JSONDecodeError):
                LOGGER.warning(
                    "Ignoring unreadable video job metadata."
                )
                continue

            if stored.get("job_id") != job_id:
                continue
            job = VideoJob(
                job_id=job_id,
                status=stored.get("status", "failed"),
                created_at=stored.get("created_at", self._now()),
                updated_at=stored.get("updated_at", self._now()),
                progress=stored.get("progress", {}),
                error=stored.get("error"),
                result=stored.get("result"),
                slot_reserved=False,
            )
            if job.status in {"queued", "processing", "cancelling"}:
                job.status = "failed"
                job.error = "Video processing was interrupted by a server restart."
                job.updated_at = self._now()
                self._remove_output(job_id)
                self._persist_job(job)
            elif (
                job.status == "completed"
                and not self._output_path(job_id).is_file()
            ):
                job.status = "failed"
                job.error = "The completed video output is unavailable."
                job.result = None
                job.updated_at = self._now()
                self._persist_job(job)
            self._jobs[job_id] = job

    def _metadata_path(self, job_id):
        return self.results_dir / f"{job_id}.json"

    def _output_path(self, job_id):
        return self.results_dir / f"{job_id}.mp4"

    def _remove_output(self, job_id):
        output_path = self._output_path(job_id)
        if output_path.exists():
            output_path.unlink()

    @staticmethod
    def _cleanup_temporary_directory(job):
        temporary_directory = job.temporary_directory
        if temporary_directory is not None:
            temporary_directory.cleanup()
            job.temporary_directory = None
            job.upload_path = None

    def _release_capacity(self, job):
        with self._lock:
            if job.slot_reserved:
                job.slot_reserved = False
                self._capacity.release()
