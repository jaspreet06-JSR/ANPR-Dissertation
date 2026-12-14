# 🚘 Automatic Number Plate Recognition

**Detect vehicles, locate number plates, and read plate text from images, live
camera frames, and video.** This project combines a FastAPI backend with a
browser dashboard for image analysis, live ANPR, and annotated video jobs.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV-5C3EE8?logo=opencv&logoColor=white)

| Capability | What you get |
| --- | --- |
| 🖼️ Image analysis | Vehicle and plate detections, OCR text, confidence, and annotated results |
| 📹 Video analysis | Tracked observations, job progress, and a downloadable annotated MP4 |
| 📷 Live camera | Browser camera overlays, track summaries, and processing FPS/latency |
| 📊 Evaluation | Held-out plate detection results and pipeline latency measurements |

## Example outputs

The dashboard presents each detected vehicle with its plate text, detector
confidence, OCR confidence, and validation status. Live mode also displays
tracking and processing information. These annotated frames show model output
with vehicle boxes in green and plate boxes/labels in blue.

<p align="center">
  <img src="docs/images/anpr-multiple-vehicles.jpg" alt="ANPR detecting vehicles and number plates on a road" width="49%" />
  <img src="docs/images/anpr-single-vehicle.jpg" alt="ANPR detecting a vehicle and reading its number plate" width="49%" />
</p>

<p align="center">
  <em>Multi-vehicle detection and plate recognition</em> ·
  <em>Single-vehicle detection and plate recognition</em>
</p>

Example result summary:

```text
Vehicle 1  ·  Detection 96.4%
Plate      ·  MH12AB1234
OCR        ·  89.0%  ·  Accepted
Live       ·  1 vehicle  ·  1 active track  ·  518 ms inference
```

For video, the API returns a job status first. Once processing completes, the
response includes links to the structured observations and annotated video:

```json
{
  "job_id": "<job-id>",
  "status": "completed",
  "results_url": "/api/video/jobs/<job-id>/results",
  "video_url": "/api/video/jobs/<job-id>/video"
}
```

## 🎬 Video output

Here is an annotated result from the video pipeline. Click the preview or the
link below to open the MP4:

<p align="center">
  <a href="docs/videos/annotated-anpr-demo.mp4">
    <img src="docs/images/annotated-anpr-video-poster.jpg" alt="Preview frame from an annotated ANPR video showing vehicle tracks and recognized plates" width="800" />
  </a>
</p>

<p align="center">
  <a href="docs/videos/annotated-anpr-demo.mp4">▶ Watch or download the annotated ANPR video</a>
</p>

The preview shows tracked vehicles and plate recognition overlays. The sample
clip is 47 seconds long, encoded as MP4 at 768×432 and 25 FPS.

## Held-out live pipeline results

These measurements use the project's held-out test split, simulated browser
input at a maximum of 640×480, and JPEG quality 78. They measure plate-box
detection, not OCR text accuracy.

| Metric | Baseline | Live configuration |
| --- | ---: | ---: |
| Precision | 82.42% | **99.33%** |
| Recall | 90.91% | 90.30% |
| F1 score | 86.46% | **94.60%** |
| False positives | 32 | **1** |
| Mean pipeline latency | 503 ms | 518 ms |
| Measured pipeline speed | 1.99 FPS | 1.93 FPS |

The live settings reduced false positives while keeping recall close to the
baseline. Exact plate-text accuracy, character error, false acceptance, and
temporal identity accuracy are not reported because the dataset does not
include those annotations.

## Getting started

Install the dependencies and start the FastAPI application from the project
root. Use the model files configured by the project in `models/`.

```sh
python -m venv .venv
source .venv/bin/activate       # Windows: .\\.venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open the dashboard served by the application, or browse the API docs at
`http://127.0.0.1:8000/docs`. The live camera asks for browser camera access
when you start a session.

## Video ANPR API

The backend accepts MP4 and AVI files at `POST /api/video/jobs` as multipart
form data in the `file` field. The `202 Accepted` response contains a `job_id`
and status URL. Poll `GET /api/video/jobs/{job_id}` for progress; when the job
is complete, use the returned `results_url` and `video_url` to retrieve the
tracked vehicle/plate observations and annotated MP4. Use
`DELETE /api/video/jobs/{job_id}` to request cancellation.

Video limits and sampling are configurable through environment variables:

| Variable | Default | Description |
| --- | ---: | --- |
| `ANPR_VIDEO_MAX_UPLOAD_BYTES` | `209715200` | Maximum upload size |
| `ANPR_VIDEO_MAX_DURATION_SECONDS` | `300` | Maximum source duration |
| `ANPR_VIDEO_SAMPLING_RATE_FPS` | `2.5` | Approximate ANPR frame sampling rate |
| `ANPR_VIDEO_MAX_CONCURRENT_JOBS` | `1` | Concurrent video jobs (1-8) |
| `ANPR_VIDEO_OUTPUT_CODEC` | `avc1` | Browser-compatible H.264/AVC MP4 codec; other codecs are rejected |

Temporary uploads are stored separately from image uploads and removed when
processing completes, fails, or is cancelled. Completed video results are
stored separately from image detection history. Job execution and concurrency
are managed in-process; run the API with one ASGI worker unless a shared job
queue/state backend is added.

Annotated videos are encoded as H.264/AVC in an MP4 container using OpenCV's
FFmpeg-backed `VideoWriter`. The job fails rather than falling back to a
browser-incompatible codec when the active OpenCV build cannot encode H.264.
ANPR inference runs at the configured sampling rate, while every source frame
is annotated and written at the source FPS to preserve playback duration and
timing. The latest sampled detections and tracking labels are reused between
inference frames; model inference is not run at the output frame rate.
Constant-frame-rate input is required. Variable-frame-rate timestamps and
mid-stream resolution changes are rejected rather than silently retimed.
On macOS, install FFmpeg with `brew install ffmpeg` and ensure the Python
OpenCV build used by the API is linked to an FFmpeg build with H.264 encoding
enabled. Prebuilt `opencv-python` wheels may use a bundled FFmpeg, so installing
Homebrew FFmpeg alone may not change their encoder support. A conda-forge
environment can provide linked packages with:

```sh
conda install -c conda-forge opencv ffmpeg x264
```

Restart the API after changing the active OpenCV environment.

## Live Camera

The dashboard opens `WS /api/live/ws` only after the user grants browser
camera access. On connection the server sends a `session_started` JSON
message; the browser then sends binary JPEG frames and receives JSON
`frame_result`, `frame_skipped`, or `frame_error` messages. Detection boxes
and recognition fields are returned as overlay instructions, so camera
frames are not persisted or sent to external services.

Live camera limits are configurable through environment variables:

| Variable | Default | Description |
| --- | ---: | --- |
| `ANPR_LIVE_SAMPLING_RATE_FPS` | `2.0` | Maximum requested inference rate |
| `ANPR_LIVE_PLATE_CONFIDENCE` | `0.60` | Live-only plate detector confidence selected using validation data |
| `ANPR_LIVE_FRAME_WIDTH` | `640` | Maximum accepted frame width |
| `ANPR_LIVE_FRAME_HEIGHT` | `480` | Maximum accepted frame height |
| `ANPR_LIVE_MAX_FRAME_BYTES` | `2097152` | Maximum JPEG payload size |
| `ANPR_LIVE_MAX_SESSIONS` | `2` | Maximum simultaneous WebSocket sessions |
| `ANPR_LIVE_MAX_TRACKS` | `64` | Maximum retained tracks per session |
| `ANPR_LIVE_TRACK_TTL_FRAMES` | `60` | Sampled frames to retain an unseen track |

The browser allows one JPEG frame in flight per connection. A shared
in-process inference lock serializes image, video, and live requests using the
same initialized models; live frames are skipped rather than queued when
inference is occupied. FPS and latency shown in the dashboard are measured
processing values, not real-time guarantees. As with video jobs, run one
ASGI worker unless job/session state and model coordination are moved to a
shared service.

### Live ANPR evaluation

The cleaned plate-detector dataset is under
`datasets/anpr_yolo_dataset_clean`, with YOLO bounding boxes in matching
`labels/{train,val,test}` folders. The dataset YAML contains a source-machine
path, so pass the local root explicitly. Evaluate only `val` while exploring
settings; reserve `test` for the final held-out comparison. The script
intentionally does not expose the training split:

```sh
python scripts/evaluate_live_anpr.py \
  --dataset-root datasets/anpr_yolo_dataset_clean \
  --model models/plate/plate.pt \
  --split val

python scripts/evaluate_live_anpr.py \
  --dataset-root datasets/anpr_yolo_dataset_clean \
  --model models/plate/plate.pt \
  --split val \
  --compare-ocr-candidates \
  --ocr-samples 16

python scripts/evaluate_live_anpr.py \
  --dataset-root datasets/anpr_yolo_dataset_clean \
  --model models/plate/plate.pt \
  --split test \
  --max-width 640 \
  --max-height 480 \
  --output data/live_anpr_test_metrics.json
```

The script uses the project's `PlateDetector` defaults and reports
precision/recall/F1 at a ground-truth matching IoU of 0.5. This matching IoU
is separate from detector NMS settings. The labels contain plate boxes only;
OCR exact-match, character error, false-acceptance, and temporal identity
metrics require separate text and sequence/vehicle annotations and are not
inferred from YOLO labels. Pass `--max-width 640 --max-height 480` to simulate
the current browser's maximum frame size. For threshold experiments, use only validation;
the optional `--confidence` argument is intended for that purpose. Keep
`--split test` for a final evaluation after selecting any settings.

The full pipeline evaluator simulates browser downscaling and JPEG encoding,
then runs vehicle detection, cropped-vehicle plate detection, and OCR. It also
reports measured stage latency. TrOCR must already be cached locally; setting
`HF_HUB_OFFLINE=1` prevents the run from attempting a model download:

```sh
HF_HUB_OFFLINE=1 python scripts/evaluate_live_pipeline.py \
  --dataset-root datasets/anpr_yolo_dataset_clean \
  --split val \
  --confidence 0.25
```

Use the same command with `--split test` only for the final held-out
comparison. Do not select settings based on test results.

The Live-only plate confidence of `0.60` was selected from validation data.
Live results also suppress overlapping plate boxes at IoU `0.50`; neither
setting changes Image or Video processing. The final held-out test used
640x480 maximum input dimensions and JPEG quality 78:

| Pipeline test result | Baseline | Live improvements |
| --- | ---: | ---: |
| True positives | 150 | 149 |
| False positives | 32 | 1 |
| False negatives | 15 | 16 |
| Precision | 82.42% | 99.33% |
| Recall | 90.91% | 90.30% |
| F1 | 86.46% | 94.60% |
| Mean pipeline latency | 503 ms | 518 ms |
| Measured pipeline FPS | 1.99 | 1.93 |

These are plate-box metrics on the held-out test split, not OCR recognition
accuracy. No exact registration-text labels are available, so OCR exact-match,
character accuracy, false-acceptance, and temporal identity accuracy remain
unmeasured. On 16 deterministic ground-truth validation crops, original-only
TrOCR averaged 291 ms per crop and selected an accepted result on 11/16;
multi-candidate OCR averaged 1,806 ms and also selected accepted results on
11/16. The normalized result agreed on 13/16 crops. This comparison measures
latency and agreement only, not correctness.

The complete pipeline test result above includes the Live production
confidence and duplicate suppression. Its per-image mean stage latencies were
27 ms for vehicle detection, 88 ms for plate detection, and 400 ms for OCR.
The test harness simulates browser downscaling/JPEG input; it is not a
physical-camera benchmark. Temporal consensus is covered by deterministic
mock-inference tests and is not an empirically measured recognition accuracy.
