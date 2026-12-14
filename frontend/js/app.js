
/* =========================================================
   ANPR VISION - FRONTEND APPLICATION
   Backend: FastAPI
   Vehicle Detection: YOLOv8
   Plate Detection: Custom YOLO
   OCR: TrOCR
========================================================= */

const API_BASE = window.location.origin;
const API_ENDPOINT = `${API_BASE}/api/detection/image`;

/* =========================================================
   DOM ELEMENTS
========================================================= */

const imageInput = document.getElementById("imageInput");
const selectImageButton = document.getElementById("selectImageButton");
const dropZone = document.getElementById("dropZone");
const fileName = document.getElementById("fileName");
const analyzeButton = document.getElementById("analyzeButton");

const resultCanvas = document.getElementById("resultCanvas");
const imagePlaceholder = document.getElementById("imagePlaceholder");
const vehicleResults = document.getElementById("vehicleResults");

const loadingOverlay = document.getElementById("loadingOverlay");
const errorToast = document.getElementById("errorToast");

const vehicleCountElement = document.getElementById("vehicleCount");
const plateCountElement = document.getElementById("plateCount");
const ocrCountElement = document.getElementById("ocrCount");
const processingTimeElement = document.getElementById("processingTime");

const vehiclePipeline = document.getElementById("vehiclePipeline");
const platePipeline = document.getElementById("platePipeline");
const ocrPipeline = document.getElementById("ocrPipeline");

const historyContent = document.getElementById("historyContent");
const resultCount = document.getElementById("resultCount");

let selectedFile = null;
let previewObjectUrl = null;
let toastTimeout = null;


/* =========================================================
   DYNAMIC COMPONENT STYLES
========================================================= */

const dynamicStyles = document.createElement("style");

dynamicStyles.textContent = `
    .vehicle-card,
    .history-item {
        padding: 15px;
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 11px;
        background: rgba(255, 255, 255, 0.025);
    }

    .vehicle-card-header,
    .vehicle-info,
    .history-item {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
    }

    .vehicle-card-header {
        margin-bottom: 13px;
    }

    .vehicle-type {
        color: #8bd0ff;
        font-weight: 750;
        font-size: 12px;
        text-transform: capitalize;
    }

    .confidence {
        color: #36d399;
        font-size: 11px;
        font-weight: 700;
    }

    .vehicle-info {
        flex-wrap: wrap;
        justify-content: flex-start;
        gap: 12px 18px;
    }

    .info-item {
        min-width: 90px;
        flex: 1;
    }

    .info-item span,
    .info-item strong {
        display: block;
    }

    .info-item span {
        color: #718198;
        font-size: 9px;
        letter-spacing: .5px;
    }

    .info-item strong {
        color: #dce7f5;
        font-size: 10px;
        margin-top: 3px;
        overflow-wrap: anywhere;
    }

    .plate-status {
        margin-top: 13px;
        padding: 11px;
        border-radius: 8px;
        background: rgba(86, 180, 255, .07);
        border: 1px solid rgba(86, 180, 255, .13);
        font-size: 10px;
        color: #a2b0c4;
    }

    .plate-status strong {
        display: block;
        color: #8bd0ff;
        font-size: 15px;
        letter-spacing: 1px;
        margin-top: 5px;
        overflow-wrap: anywhere;
    }

    .plate-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 7px;
        margin-top: 9px;
    }

    .plate-tag {
        padding: 4px 7px;
        border-radius: 5px;
        font-size: 9px;
        background: rgba(255,255,255,.06);
        color: #a2b0c4;
    }

    .plate-tag.accepted {
        color: #36d399;
        background: rgba(54, 211, 153, .09);
    }

    .plate-tag.rejected {
        color: #fb7185;
        background: rgba(251, 113, 133, .09);
    }

    .history-item {
        padding: 14px;
    }

    .history-item > div {
        min-width: 0;
    }

    .history-item strong {
        display: block;
        font-size: 11px;
        overflow-wrap: anywhere;
    }

    .history-meta {
        color: #718198;
        font-size: 10px;
        margin-top: 5px;
    }

    .history-button {
        flex-shrink: 0;
        padding: 7px 13px;
        border: 1px solid rgba(86, 180, 255, .3);
        border-radius: 7px;
        background: rgba(86, 180, 255, .1);
        color: #8bd0ff;
        font-size: 10px;
        font-weight: 700;
    }

    .history-button:hover {
        background: rgba(86, 180, 255, .2);
    }

    .pipeline-step.completed .pipeline-number {
        border-color: rgba(54, 211, 153, .3);
        color: #36d399;
        background: rgba(54, 211, 153, .08);
    }

    .pipeline-step.active .pipeline-number {
        border-color: rgba(86, 180, 255, .5);
        color: #8bd0ff;
        background: rgba(86, 180, 255, .13);
    }

    .pipeline-step.failed .pipeline-number {
        border-color: rgba(251, 113, 133, .4);
        color: #fb7185;
    }

    .drop-zone.drag-over {
        border-color: #56b4ff;
        background: rgba(86, 180, 255, .1);
    }

    .analyze-button:disabled {
        cursor: not-allowed;
    }
`;

document.head.appendChild(dynamicStyles);


/* =========================================================
   INITIALIZATION
========================================================= */

document.addEventListener("DOMContentLoaded", () => {
    loadHistory();
    resetPipeline();
    initVideoAnalysis();
    initLiveCamera();
});


/* =========================================================
   FILE SELECTION
========================================================= */

selectImageButton.addEventListener("click", (event) => {
    event.stopPropagation();
    imageInput.click();
});

dropZone.addEventListener("click", (event) => {
    if (event.target.closest("button")) return;
    imageInput.click();
});

imageInput.addEventListener("change", () => {
    if (imageInput.files && imageInput.files.length > 0) {
        handleSelectedFile(imageInput.files[0]);
    }
});


/* =========================================================
   DRAG AND DROP
========================================================= */

dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", (event) => {
    if (!dropZone.contains(event.relatedTarget)) {
        dropZone.classList.remove("drag-over");
    }
});

dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("drag-over");

    const files = event.dataTransfer.files;

    if (files.length > 0) {
        handleSelectedFile(files[0]);
    }
});


/* =========================================================
   HANDLE SELECTED IMAGE
========================================================= */

function handleSelectedFile(file) {
    const allowedTypes = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ];

    if (!allowedTypes.includes(file.type)) {
        showError("Please select a JPG, PNG or WEBP image.");
        return;
    }

    if (file.size > 15 * 1024 * 1024) {
        showError("Image size must be less than 15 MB.");
        return;
    }

    selectedFile = file;

    fileName.textContent = file.name;
    analyzeButton.disabled = false;

    if (previewObjectUrl) {
        URL.revokeObjectURL(previewObjectUrl);
    }

    previewObjectUrl = URL.createObjectURL(file);

    drawImage(previewObjectUrl, []);

    resetStatistics();
    resetPipeline();

    vehicleResults.innerHTML = `
        <div class="empty-result">
            Image selected. Run the analysis to view recognition results.
        </div>
    `;

    if (resultCount) {
        resultCount.textContent = "0";
    }
}


/* =========================================================
   ANALYZE IMAGE
========================================================= */

analyzeButton.addEventListener("click", analyzeImage);

async function analyzeImage() {
    if (!selectedFile) {
        showError("Please select an image first.");
        return;
    }

    const formData = new FormData();
    formData.append("file", selectedFile);

    setLoading(true);
    analyzeButton.disabled = true;

    resetPipeline();
    setPipelineState(vehiclePipeline, "active");

    try {
        const response = await fetch(API_ENDPOINT, {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Image analysis failed."
            );
        }

        if (data.success === false) {
            throw new Error("The ANPR pipeline could not process this image.");
        }

        console.log("ANPR API response:", data);

        displayResults(data);
        await loadHistory();

    } catch (error) {
        console.error("ANPR analysis error:", error);
        showError(error.message || "Unable to analyze image.");

        resetPipeline();

    } finally {
        setLoading(false);
        analyzeButton.disabled = !selectedFile;
    }
}


/* =========================================================
   DISPLAY ANALYSIS RESULTS
========================================================= */

function displayResults(data) {
    const summary = data.summary || {};
    const vehicles = Array.isArray(data.vehicles) ? data.vehicles : [];

    const processingMs = data.processing?.time_ms;

    vehicleCountElement.textContent =
        summary.vehicles_detected ?? vehicles.length;

    plateCountElement.textContent =
        summary.plates_detected ?? countPlates(vehicles);

    ocrCountElement.textContent =
        summary.ocr_results ?? countOCRResults(vehicles);

    processingTimeElement.textContent =
        processingMs !== undefined && processingMs !== null
            ? `${Number(processingMs).toFixed(2)} ms`
            : "--";

    if (resultCount) {
        resultCount.textContent = vehicles.length;
    }

    renderVehicleResults(vehicles);

    const annotatedImage = data.files?.annotated_image;

    if (annotatedImage) {
        drawImage(resolveBackendPath(annotatedImage), []);
    } else if (selectedFile) {
        drawImage(
            URL.createObjectURL(selectedFile),
            vehicles
        );
    }

    updatePipelineFromResults(vehicles);
}


/* =========================================================
   RESULT COUNTERS
========================================================= */

function countPlates(vehicles) {
    return vehicles.reduce((total, vehicle) => {
        return total + (vehicle.license_plates?.length || 0);
    }, 0);
}

function countOCRResults(vehicles) {
    return vehicles.reduce((total, vehicle) => {
        const plates = vehicle.license_plates || [];

        return total + plates.filter(plate => {
            return plate.ocr?.success === true;
        }).length;
    }, 0);
}


/* =========================================================
   RENDER VEHICLE AND PLATE RESULTS
========================================================= */

function renderVehicleResults(vehicles) {
    vehicleResults.innerHTML = "";

    if (!vehicles.length) {
        vehicleResults.innerHTML = `
            <div class="empty-result">
                No vehicles detected in this image.
            </div>
        `;
        return;
    }

    vehicles.forEach((vehicle, index) => {
        const card = document.createElement("div");
        card.className = "vehicle-card";

        const confidence = Number(vehicle.confidence || 0) * 100;
        const bbox = vehicle.bbox || {};

        const plates = Array.isArray(vehicle.license_plates)
            ? vehicle.license_plates
            : [];

        card.innerHTML = `
            <div class="vehicle-card-header">
                <span class="vehicle-type">
                    ${escapeHTML(vehicle.vehicle_type || "Vehicle")}
                    #${escapeHTML(vehicle.vehicle_id ?? index + 1)}
                </span>
                <span class="confidence">${confidence.toFixed(1)}%</span>
            </div>

            <div class="vehicle-info">
                <div class="info-item">
                    <span>VEHICLE ID</span>
                    <strong>#${escapeHTML(vehicle.vehicle_id ?? index + 1)}</strong>
                </div>

                <div class="info-item">
                    <span>CONFIDENCE</span>
                    <strong>${confidence.toFixed(1)}%</strong>
                </div>

                <div class="info-item">
                    <span>BOUNDING BOX</span>
                    <strong>
                        ${formatCoordinate(bbox.x1)}, ${formatCoordinate(bbox.y1)}
                        to
                        ${formatCoordinate(bbox.x2)}, ${formatCoordinate(bbox.y2)}
                    </strong>
                </div>
            </div>
        `;

        if (plates.length) {
            plates.forEach((plate, plateIndex) => {
                card.appendChild(createPlateResult(plate, plateIndex));
            });
        } else {
            const noPlate = document.createElement("div");
            noPlate.className = "plate-status";
            noPlate.innerHTML = `
                License plate
                <strong>Not detected</strong>
            `;
            card.appendChild(noPlate);
        }

        vehicleResults.appendChild(card);
    });
}


/* =========================================================
   CREATE LICENSE PLATE RESULT
========================================================= */

function createPlateResult(plate, index) {
    const wrapper = document.createElement("div");
    wrapper.className = "plate-status";

    const ocr = plate.ocr || {};
    const quality = plate.quality || {};
    const visibility = plate.visibility || {};

    const registration = ocr.recognized_text ||
        ocr.raw_text ||
        "Text not recognized";

    const confidence = ocr.confidence_percent ??
        (ocr.confidence !== undefined
            ? Number(ocr.confidence) * 100
            : null);

    const isAccepted =
        ocr.status === "accepted" ||
        ocr.format_valid === true;

    const statusText = ocr.status
        ? formatStatus(ocr.status)
        : (ocr.success ? "OCR completed" : "OCR unavailable");

    const plateConfidence = Number(plate.confidence || 0) * 100;

    wrapper.innerHTML = `
        <div>LICENSE PLATE ${index + 1}</div>

        <strong>${escapeHTML(registration)}</strong>

        <div class="plate-meta">
            <span class="plate-tag ${isAccepted ? "accepted" : "rejected"}">
                ${escapeHTML(statusText)}
            </span>

            <span class="plate-tag">
                Detection ${plateConfidence.toFixed(1)}%
            </span>

            ${
                confidence !== null
                    ? `<span class="plate-tag">OCR ${Number(confidence).toFixed(1)}%</span>`
                    : ""
            }

            ${
                quality.status
                    ? `<span class="plate-tag">Quality: ${escapeHTML(quality.status)}</span>`
                    : ""
            }

            ${
                visibility.status
                    ? `<span class="plate-tag">Visibility: ${escapeHTML(visibility.status)}</span>`
                    : ""
            }
        </div>
    `;

    return wrapper;
}


/* =========================================================
   PIPELINE STATUS
========================================================= */

function resetPipeline() {
    [vehiclePipeline, platePipeline, ocrPipeline].forEach(step => {
        if (!step) return;

        step.classList.remove("active", "completed", "failed");

        const state = step.querySelector(".pipeline-state");
        if (state) state.textContent = "Ready";
    });
}

function setPipelineState(element, state) {
    if (!element) return;

    element.classList.remove("active", "completed", "failed");
    element.classList.add(state);

    const label = element.querySelector(".pipeline-state");

    if (label) {
        const labels = {
            active: "Processing",
            completed: "Completed",
            failed: "Failed"
        };

        label.textContent = labels[state] || "Ready";
    }
}

function updatePipelineFromResults(vehicles) {
    setPipelineState(vehiclePipeline, "completed");

    const platesDetected = countPlates(vehicles);
    const ocrDetected = countOCRResults(vehicles);

    if (platesDetected > 0) {
        setPipelineState(platePipeline, "completed");
    } else {
        setPipelineState(platePipeline, "failed");
    }

    if (ocrDetected > 0) {
        setPipelineState(ocrPipeline, "completed");
    } else {
        setPipelineState(ocrPipeline, "failed");
    }
}


/* =========================================================
   DRAW IMAGE AND DETECTION BOXES
========================================================= */

function drawImage(imageURL, vehicles = []) {
    const image = new Image();

    image.onload = () => {
        const maxWidth = 1100;
        const maxHeight = 650;

        const scale = Math.min(
            maxWidth / image.naturalWidth,
            maxHeight / image.naturalHeight,
            1
        );

        const width = Math.round(image.naturalWidth * scale);
        const height = Math.round(image.naturalHeight * scale);

        resultCanvas.width = width;
        resultCanvas.height = height;

        const context = resultCanvas.getContext("2d");

        context.clearRect(0, 0, width, height);
        context.drawImage(image, 0, 0, width, height);

        if (vehicles.length) {
            drawDetectionBoxes(
                context,
                vehicles,
                image.naturalWidth,
                image.naturalHeight,
                width,
                height
            );
        }

        resultCanvas.style.display = "block";
        imagePlaceholder.style.display = "none";
    };

    image.onerror = () => {
        console.error("Unable to load image:", imageURL);
        showError("Unable to display the image preview.");
    };

    image.src = imageURL;
}


/* =========================================================
   DRAW VEHICLE AND PLATE BOXES
========================================================= */

function drawDetectionBoxes(
    context,
    vehicles,
    originalWidth,
    originalHeight,
    displayWidth,
    displayHeight
) {
    const scaleX = displayWidth / originalWidth;
    const scaleY = displayHeight / originalHeight;

    vehicles.forEach(vehicle => {
        if (vehicle.bbox) {
            drawBox(
                context,
                vehicle.bbox,
                scaleX,
                scaleY,
                "#36d399",
                `${vehicle.vehicle_type || "Vehicle"} ${(
                    Number(vehicle.confidence || 0) * 100
                ).toFixed(1)}%`
            );
        }

        (vehicle.license_plates || []).forEach(plate => {
            if (plate.bbox) {
                const plateText =
                    plate.ocr?.recognized_text || "Number plate";

                drawBox(
                    context,
                    plate.bbox,
                    scaleX,
                    scaleY,
                    "#56b4ff",
                    plateText
                );
            }
        });
    });
}

function drawBox(context, box, scaleX, scaleY, color, label) {
    const x = Number(box.x1 || 0) * scaleX;
    const y = Number(box.y1 || 0) * scaleY;

    const width =
        (Number(box.x2 || 0) - Number(box.x1 || 0)) * scaleX;

    const height =
        (Number(box.y2 || 0) - Number(box.y1 || 0)) * scaleY;

    context.save();

    context.strokeStyle = color;
    context.lineWidth = 3;
    context.strokeRect(x, y, width, height);

    context.font = "bold 12px Arial";

    const textWidth = context.measureText(label).width;
    const labelY = Math.max(0, y - 23);

    context.fillStyle = color;
    context.fillRect(x, labelY, textWidth + 12, 22);

    context.fillStyle = "#07111c";
    context.fillText(label, x + 6, labelY + 15);

    context.restore();
}


/* =========================================================
   NAVIGATION
========================================================= */

const navItems = document.querySelectorAll(".nav-item");
const sections = document.querySelectorAll(".page-section");

function showSection(sectionId) {
    activeSectionId = sectionId;

    navItems.forEach(item => {
        item.classList.toggle(
            "active",
            item.dataset.section === sectionId
        );
    });

    sections.forEach(section => {
        section.classList.toggle(
            "active-section",
            section.id === sectionId
        );
    });

    if (sectionId === "history") {
        loadHistory();
    }

    if (sectionId === "video") {
        resumeVideoJob();
    } else {
        stopVideoPolling();
    }

    if (sectionId !== "camera") {
        stopLiveCamera();
    }
}

navItems.forEach(button => {
    button.addEventListener("click", () => {
        showSection(button.dataset.section);
    });
});

document.querySelectorAll("[data-go-dashboard]").forEach(button => {
    button.addEventListener("click", () => {
        showSection("dashboard");
    });
});


/* =========================================================
   LOADING OVERLAY
========================================================= */

function setLoading(isLoading) {
    loadingOverlay.classList.toggle("active", isLoading);
    loadingOverlay.classList.toggle("show", isLoading);
}


/* =========================================================
   ERROR TOAST
========================================================= */

function showError(message) {
    errorToast.textContent = message;
    errorToast.classList.add("show");

    if (toastTimeout) {
        clearTimeout(toastTimeout);
    }

    toastTimeout = setTimeout(() => {
        errorToast.classList.remove("show");
    }, 4000);
}


/* =========================================================
   RESET STATISTICS
========================================================= */

function resetStatistics() {
    vehicleCountElement.textContent = "0";
    plateCountElement.textContent = "0";
    ocrCountElement.textContent = "0";
    processingTimeElement.textContent = "--";

    if (resultCount) {
        resultCount.textContent = "0";
    }
}


/* =========================================================
   DETECTION HISTORY
========================================================= */

async function loadHistory() {
    if (!historyContent) return;

    try {
        const response = await fetch(`${API_BASE}/api/results/`);

        if (!response.ok) {
            throw new Error("Unable to retrieve detection history.");
        }

        const data = await response.json();

        if (!Array.isArray(data.results) || data.results.length === 0) {
            historyContent.innerHTML = `
                <div class="empty-result">
                    No previous results available.
                </div>
            `;
            return;
        }

        historyContent.innerHTML = "";

        data.results.forEach(result => {
            const item = document.createElement("div");
            item.className = "history-item";

            const summary = result.summary || {};
            const filename = result.image?.filename || "Unknown image";
            const vehicles = summary.vehicles_detected ?? 0;
            const plates = summary.plates_detected ?? 0;
            const time = result.processing?.time_ms ?? 0;

            const details = document.createElement("div");

            const title = document.createElement("strong");
            title.textContent = filename;

            const meta = document.createElement("div");
            meta.className = "history-meta";
            meta.textContent =
                `${vehicles} vehicle(s) · ${plates} plate(s) · ${Number(time).toFixed(2)} ms`;

            details.appendChild(title);
            details.appendChild(meta);

            const viewButton = document.createElement("button");
            viewButton.className = "history-button";
            viewButton.type = "button";
            viewButton.textContent = "View";

            viewButton.addEventListener("click", () => {
                viewHistoryResult(result.result_id);
            });

            item.appendChild(details);
            item.appendChild(viewButton);

            historyContent.appendChild(item);
        });

    } catch (error) {
        console.error("History loading error:", error);

        historyContent.innerHTML = `
            <div class="empty-result">
                Unable to load history. Check that the backend is running.
            </div>
        `;
    }
}


/* =========================================================
   VIEW HISTORY RESULT
========================================================= */

async function viewHistoryResult(resultId) {
    try {
        const response = await fetch(
            `${API_BASE}/api/results/${encodeURIComponent(resultId)}`
        );

        const result = await response.json();

        if (!response.ok) {
            throw new Error(
                result.detail || "Unable to load selected result."
            );
        }

        if (result.success === false) {
            throw new Error("The saved result could not be loaded.");
        }

        showSection("dashboard");

        displayResults(result);

        const filename = result.image?.filename || "Saved image";
        fileName.textContent = `History: ${filename}`;

        selectedFile = null;
        analyzeButton.disabled = true;

    } catch (error) {
        console.error("History result error:", error);
        showError(error.message);
    }
}


/* =========================================================
   UTILITY FUNCTIONS
========================================================= */

function resolveBackendPath(path) {
    if (!path) return "";

    if (/^https?:\/\//i.test(path)) {
        return path;
    }

    return `${API_BASE}${path.startsWith("/") ? "" : "/"}${path}`;
}

function formatCoordinate(value) {
    return value !== undefined && value !== null
        ? Math.round(Number(value))
        : "--";
}

function formatStatus(status) {
    return String(status)
        .replaceAll("_", " ")
        .replace(/\b\w/g, character => character.toUpperCase());
}

function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, character => {
        const replacements = {
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
        };

        return replacements[character];
    });
}


/* =========================================================
   VIDEO ANPR
========================================================= */

const VIDEO_JOB_STORAGE_KEY = "anpr.videoJobId";
const VIDEO_MAX_UPLOAD_BYTES = 200 * 1024 * 1024;
const VIDEO_MAX_DURATION_SECONDS = 300;
const VIDEO_POLL_INTERVAL_MS = 2500;
const VIDEO_MAX_POLL_INTERVAL_MS = 15000;
const VIDEO_REQUEST_TIMEOUT_MS = 20000;
const VIDEO_UPLOAD_TIMEOUT_MS = 120000;

const videoInput = document.getElementById("videoInput");
const videoDropZone = document.getElementById("videoDropZone");
const selectVideoButton = document.getElementById("selectVideoButton");
const submitVideoButton = document.getElementById("submitVideoButton");
const videoMetadataProbe = document.getElementById("videoMetadataProbe");
const videoFileSummary = document.getElementById("videoFileSummary");
const videoFileName = document.getElementById("videoFileName");
const videoFileMetadata = document.getElementById("videoFileMetadata");
const videoUploadMessage = document.getElementById("videoUploadMessage");
const videoJobEmpty = document.getElementById("videoJobEmpty");
const videoJobState = document.getElementById("videoJobState");
const videoStatusBadge = document.getElementById("videoStatusBadge");
const videoJobIdLabel = document.getElementById("videoJobIdLabel");
const videoJobDescription = document.getElementById("videoJobDescription");
const videoProgressTrack = document.getElementById("videoProgressTrack");
const videoProgressBar = document.getElementById("videoProgressBar");
const videoProgressPercent = document.getElementById("videoProgressPercent");
const videoProgressFrames = document.getElementById("videoProgressFrames");
const videoJobMessage = document.getElementById("videoJobMessage");
const cancelVideoButton = document.getElementById("cancelVideoButton");
const videoResultsPanel = document.getElementById("videoResultsPanel");
const annotatedVideoPlayer = document.getElementById("annotatedVideoPlayer");
const annotatedVideoMetadata = document.getElementById("annotatedVideoMetadata");
const downloadVideoButton = document.getElementById("downloadVideoButton");
const videoResultsError = document.getElementById("videoResultsError");
const videoResultsErrorText = document.getElementById("videoResultsErrorText");
const retryVideoResultsButton = document.getElementById("retryVideoResultsButton");
const videoSummaryMetadata = document.getElementById("videoSummaryMetadata");
const videoTrackedVehicleCount = document.getElementById("videoTrackedVehicleCount");
const videoPlateObservationCount = document.getElementById("videoPlateObservationCount");
const videoSelectedCandidateCount = document.getElementById("videoSelectedCandidateCount");
const videoAcceptedCount = document.getElementById("videoAcceptedCount");
const videoReviewCount = document.getElementById("videoReviewCount");
const videoNotRecognizedCount = document.getElementById("videoNotRecognizedCount");
const videoVehicleCardCount = document.getElementById("videoVehicleCardCount");
const videoVehicleResults = document.getElementById("videoVehicleResults");

const ACTIVE_VIDEO_JOB_STATUSES = new Set([
    "queued",
    "processing",
    "cancelling"
]);

let activeSectionId = "dashboard";
let selectedVideoFile = null;
let videoPreviewObjectUrl = null;
let videoJobId = null;
let videoJob = null;
let videoJobResult = null;
let isSubmittingVideo = false;
let isCancellingVideo = false;
let videoPollController = null;
let videoPollTimeout = null;
let videoPollBackoffMs = VIDEO_POLL_INTERVAL_MS;

function initVideoAnalysis() {
    if (!videoInput || !videoDropZone || !submitVideoButton) return;

    selectVideoButton.addEventListener("click", event => {
        event.stopPropagation();
        if (!selectVideoButton.disabled) videoInput.click();
    });

    videoDropZone.addEventListener("click", event => {
        if (event.target.closest("button")) return;
        if (!videoInput.disabled) videoInput.click();
    });

    videoDropZone.addEventListener("keydown", event => {
        if (
            (event.key === "Enter" || event.key === " ") &&
            event.target === videoDropZone &&
            !videoInput.disabled
        ) {
            event.preventDefault();
            videoInput.click();
        }
    });

    videoInput.addEventListener("change", () => {
        const [file] = videoInput.files || [];
        if (file) handleSelectedVideo(file);
        videoInput.value = "";
    });

    videoDropZone.addEventListener("dragover", event => {
        event.preventDefault();
        if (!videoInput.disabled) videoDropZone.classList.add("drag-over");
    });

    videoDropZone.addEventListener("dragleave", event => {
        if (!videoDropZone.contains(event.relatedTarget)) {
            videoDropZone.classList.remove("drag-over");
        }
    });

    videoDropZone.addEventListener("drop", event => {
        event.preventDefault();
        videoDropZone.classList.remove("drag-over");
        if (videoInput.disabled) return;

        const [file] = event.dataTransfer?.files || [];
        if (file) handleSelectedVideo(file);
    });

    submitVideoButton.addEventListener("click", submitVideo);
    cancelVideoButton.addEventListener("click", cancelVideoJob);
    retryVideoResultsButton.addEventListener("click", () => {
        if (videoJob?.status === "completed") {
            loadVideoResults(videoJob);
        }
    });

    videoMetadataProbe.addEventListener("loadedmetadata", updateVideoMetadata);
    videoMetadataProbe.addEventListener("error", () => {
        if (!selectedVideoFile) return;
        videoFileMetadata.textContent =
            `${formatVideoFileSize(selectedVideoFile.size)} · Metadata unavailable; the server will validate the video.`;
    });

    videoJobId = readStoredVideoJobId();
    if (videoJobId) {
        videoJobIdLabel.textContent = `Job ${videoJobId}`;
        videoJobEmpty.hidden = true;
        videoJobState.hidden = false;
        videoJobDescription.textContent =
            "A saved video job is available. Open this section to refresh its status.";
        updateVideoControls();
    }

    document.addEventListener("visibilitychange", handleVideoVisibilityChange);
    window.addEventListener("pagehide", handleVideoPageHide);
    window.addEventListener("pageshow", () => {
        if (activeSectionId === "video" && !document.hidden) {
            resumeVideoJob();
        }
    });
}

function readStoredVideoJobId() {
    try {
        const storedId = localStorage.getItem(VIDEO_JOB_STORAGE_KEY);
        if (storedId && /^[0-9a-f]{32}$/i.test(storedId)) {
            return storedId;
        }
        if (storedId) localStorage.removeItem(VIDEO_JOB_STORAGE_KEY);
    } catch (error) {
        console.warn("Unable to restore the saved video job:", error);
    }
    return null;
}

function storeVideoJobId(jobId) {
    videoJobId = jobId;
    try {
        localStorage.setItem(VIDEO_JOB_STORAGE_KEY, jobId);
    } catch (error) {
        console.warn("Unable to persist the video job ID:", error);
    }
}

function removeStoredVideoJobId() {
    videoJobId = null;
    try {
        localStorage.removeItem(VIDEO_JOB_STORAGE_KEY);
    } catch (error) {
        console.warn("Unable to clear the saved video job ID:", error);
    }
}

function handleSelectedVideo(file) {
    if (hasActiveVideoJob() || isSubmittingVideo) {
        setVideoUploadMessage(
            "Wait for the current video job to finish or cancel it before starting another.",
            "warning"
        );
        return;
    }

    const extension = file.name.split(".").pop()?.toLowerCase();
    const allowedMimeTypes = {
        mp4: ["video/mp4"],
        avi: ["video/x-msvideo", "video/avi"]
    };

    if (!extension || !allowedMimeTypes[extension]) {
        clearSelectedVideo();
        setVideoUploadMessage("Choose an MP4 or AVI video.", "error");
        return;
    }

    if (!allowedMimeTypes[extension].includes(file.type.toLowerCase())) {
        clearSelectedVideo();
        setVideoUploadMessage(
            "The browser could not confirm a supported video MIME type. Choose an MP4 or AVI file with a recognized type.",
            "error"
        );
        return;
    }

    if (file.size === 0) {
        clearSelectedVideo();
        setVideoUploadMessage("The selected video file is empty.", "error");
        return;
    }

    if (file.size > VIDEO_MAX_UPLOAD_BYTES) {
        clearSelectedVideo();
        setVideoUploadMessage(
            `Video files must be no larger than ${formatVideoFileSize(VIDEO_MAX_UPLOAD_BYTES)}.`,
            "error"
        );
        return;
    }

    clearStoredVideoJobId();
    clearVideoResults();
    selectedVideoFile = file;
    videoMetadataProbe.dataset.durationInvalid = "false";
    videoFileSummary.hidden = false;
    videoFileName.textContent = file.name;
    videoFileMetadata.textContent =
        `${formatVideoFileSize(file.size)} · Reading video metadata…`;
    setVideoUploadMessage("", "");

    if (videoPreviewObjectUrl) {
        URL.revokeObjectURL(videoPreviewObjectUrl);
    }
    videoPreviewObjectUrl = URL.createObjectURL(file);
    videoMetadataProbe.src = videoPreviewObjectUrl;
    videoMetadataProbe.load();
    updateVideoControls();
}

function updateVideoMetadata() {
    if (!selectedVideoFile) return;

    const duration = videoMetadataProbe.duration;
    const dimensions = (
        videoMetadataProbe.videoWidth > 0 &&
        videoMetadataProbe.videoHeight > 0
    )
        ? `${videoMetadataProbe.videoWidth} × ${videoMetadataProbe.videoHeight}`
        : "Dimensions unavailable";
    const durationText = Number.isFinite(duration)
        ? formatVideoDuration(duration)
        : "Duration unavailable";

    videoFileMetadata.textContent =
        `${formatVideoFileSize(selectedVideoFile.size)} · ${dimensions} · ${durationText}`;

    if (Number.isFinite(duration) && duration > VIDEO_MAX_DURATION_SECONDS) {
        setVideoUploadMessage(
            `Video duration exceeds the ${formatVideoDuration(VIDEO_MAX_DURATION_SECONDS)} server limit.`,
            "error"
        );
        videoMetadataProbe.dataset.durationInvalid = "true";
    } else {
        videoMetadataProbe.dataset.durationInvalid = "false";
        setVideoUploadMessage("", "");
    }
    updateVideoControls();
}

function clearSelectedVideo() {
    selectedVideoFile = null;
    videoInput.value = "";
    videoFileSummary.hidden = true;
    videoMetadataProbe.removeAttribute("src");
    delete videoMetadataProbe.dataset.durationInvalid;
    videoMetadataProbe.load();
    if (videoPreviewObjectUrl) {
        URL.revokeObjectURL(videoPreviewObjectUrl);
        videoPreviewObjectUrl = null;
    }
    updateVideoControls();
}

function clearStoredVideoJobId() {
    stopVideoPolling();
    removeStoredVideoJobId();
    videoJob = null;
    videoJobResult = null;
    videoJobEmpty.hidden = false;
    videoJobState.hidden = true;
    videoJobMessage.hidden = true;
}

function setVideoUploadMessage(message, type) {
    videoUploadMessage.textContent = message;
    videoUploadMessage.className = `video-message ${type}`.trim();
    videoUploadMessage.hidden = !message;
}

function setVideoJobMessage(message, type = "") {
    videoJobMessage.textContent = message;
    videoJobMessage.className = `video-message ${type}`.trim();
    videoJobMessage.hidden = !message;
}

function hasActiveVideoJob() {
    return Boolean(
        videoJobId &&
        (!videoJob || ACTIVE_VIDEO_JOB_STATUSES.has(videoJob.status))
    );
}

function updateVideoControls() {
    const blocked = isSubmittingVideo || hasActiveVideoJob();
    selectVideoButton.disabled = blocked;
    videoInput.disabled = blocked;
    videoDropZone.classList.toggle("is-disabled", blocked);
    submitVideoButton.disabled = Boolean(
        blocked ||
        !selectedVideoFile ||
        videoMetadataProbe.dataset.durationInvalid === "true"
    );

    const label = submitVideoButton.querySelector("span");
    if (label) {
        label.textContent = isSubmittingVideo
            ? "Uploading video…"
            : "Start video ANPR";
    }
}

async function submitVideo() {
    if (!selectedVideoFile || isSubmittingVideo || hasActiveVideoJob()) return;

    const formData = new FormData();
    formData.append("file", selectedVideoFile, selectedVideoFile.name);
    isSubmittingVideo = true;
    setVideoUploadMessage("Uploading and validating your video…", "");
    updateVideoControls();

    try {
        const job = await requestVideoJSON(
            `${API_BASE}/api/video/jobs`,
            {
                method: "POST",
                body: formData
            },
            VIDEO_UPLOAD_TIMEOUT_MS
        );

        if (!job.job_id) {
            throw new Error("The video API response did not include a job ID.");
        }

        storeVideoJobId(job.job_id);
        videoJob = job;
        videoJobResult = null;
        renderVideoJob(job);
        videoInput.value = "";
        selectedVideoFile = null;
        if (videoPreviewObjectUrl) {
            URL.revokeObjectURL(videoPreviewObjectUrl);
            videoPreviewObjectUrl = null;
        }
        videoMetadataProbe.removeAttribute("src");
        videoMetadataProbe.load();
        setVideoUploadMessage("Video accepted. Processing is running in the background.", "");
        updateVideoControls();
        resumeVideoJob();
    } catch (error) {
        console.error("Video upload error:", error);
        setVideoUploadMessage(
            error.message || "Unable to submit the video. Check your connection and try again.",
            "error"
        );
    } finally {
        isSubmittingVideo = false;
        updateVideoControls();
    }
}

async function requestVideoJSON(url, options = {}, timeoutMs = VIDEO_REQUEST_TIMEOUT_MS) {
    const controller = new AbortController();
    const parentSignal = options.signal;
    let timedOut = false;
    const timer = setTimeout(() => {
        timedOut = true;
        controller.abort();
    }, timeoutMs);
    const abortFromParent = () => controller.abort();

    if (parentSignal) {
        if (parentSignal.aborted) {
            clearTimeout(timer);
            throw new DOMException("Request was cancelled.", "AbortError");
        }
        parentSignal.addEventListener("abort", abortFromParent, { once: true });
    }

    try {
        const response = await fetch(url, {
            ...options,
            signal: controller.signal
        });
        let body;
        try {
            body = await response.json();
        } catch {
            body = {};
        }
        if (!response.ok) {
            const error = new Error(
                body.detail || `Video API request failed (${response.status}).`
            );
            error.status = response.status;
            throw error;
        }
        return body;
    } catch (error) {
        if (parentSignal?.aborted) throw error;
        if (timedOut) {
            throw new Error("The video request timed out. Check the connection and retry.");
        }
        if (error.status) throw error;
        throw new Error("Unable to reach the video service. Check that the backend is running.");
    } finally {
        clearTimeout(timer);
        parentSignal?.removeEventListener("abort", abortFromParent);
    }
}

function resumeVideoJob() {
    if (
        !videoJobId ||
        activeSectionId !== "video" ||
        document.hidden
    ) {
        return;
    }

    if (videoJob?.status === "completed") {
        if (!videoJobResult) loadVideoResults(videoJob);
        return;
    }
    if (
        videoJob &&
        ["failed", "cancelled"].includes(videoJob.status)
    ) {
        return;
    }
    startVideoPolling();
}

function startVideoPolling() {
    if (
        !videoJobId ||
        activeSectionId !== "video" ||
        document.hidden ||
        videoPollController ||
        videoPollTimeout
    ) {
        return;
    }

    const controller = new AbortController();
    videoPollController = controller;
    pollVideoJob(controller);
}

async function pollVideoJob(controller) {
    let shouldContinue = false;
    let nextDelay = VIDEO_POLL_INTERVAL_MS;

    try {
        const statusUrl = `${API_BASE}/api/video/jobs/${encodeURIComponent(videoJobId)}`;
        const job = await requestVideoJSON(
            statusUrl,
            { signal: controller.signal }
        );
        videoJob = job;
        videoPollBackoffMs = VIDEO_POLL_INTERVAL_MS;
        renderVideoJob(job);

        if (job.status === "completed") {
            await loadVideoResults(job, controller.signal);
        } else if (job.status === "failed" || job.status === "cancelled") {
            shouldContinue = false;
        } else {
            shouldContinue = true;
        }
    } catch (error) {
        if (controller.signal.aborted) return;

        if (error.status === 404) {
            videoJob = {
                job_id: videoJobId,
                status: "failed",
                error: "This saved video job is no longer available."
            };
            renderVideoJob(videoJob);
            shouldContinue = false;
        } else {
            setVideoJobMessage(
                `${error.message} Retrying automatically…`,
                "warning"
            );
            shouldContinue = true;
            nextDelay = videoPollBackoffMs;
            videoPollBackoffMs = Math.min(
                videoPollBackoffMs * 2,
                VIDEO_MAX_POLL_INTERVAL_MS
            );
        }
    } finally {
        if (videoPollController === controller) {
            videoPollController = null;
        }
        if (
            shouldContinue &&
            !controller.signal.aborted &&
            activeSectionId === "video" &&
            !document.hidden
        ) {
            videoPollTimeout = setTimeout(() => {
                videoPollTimeout = null;
                startVideoPolling();
            }, nextDelay);
        }
    }
}

async function cancelVideoJob() {
    if (!videoJobId || isCancellingVideo || !hasActiveVideoJob()) return;

    isCancellingVideo = true;
    cancelVideoButton.disabled = true;
    cancelVideoButton.textContent = "Requesting cancellation…";

    try {
        const jobUrl = `${API_BASE}/api/video/jobs/${encodeURIComponent(videoJobId)}`;
        const job = await requestVideoJSON(jobUrl, { method: "DELETE" });
        videoJob = job;
        renderVideoJob(job);
        if (ACTIVE_VIDEO_JOB_STATUSES.has(job.status)) {
            setVideoJobMessage(
                "Cancellation requested. Waiting for the current frame to finish…",
                "warning"
            );
        }
        resumeVideoJob();
    } catch (error) {
        setVideoJobMessage(
            error.message || "Unable to cancel the video job. Try again.",
            "error"
        );
        cancelVideoButton.disabled = false;
        cancelVideoButton.textContent = "Cancel processing";
    } finally {
        isCancellingVideo = false;
    }
}

function renderVideoJob(job) {
    videoJobEmpty.hidden = true;
    videoJobState.hidden = false;
    videoJobIdLabel.textContent = job.job_id ? `Job ${job.job_id}` : "";
    videoStatusBadge.className =
        `video-status-badge ${String(job.status || "queued").toLowerCase()}`;
    videoStatusBadge.textContent = formatVideoJobStatus(job.status);

    const descriptions = {
        queued: "Your upload has been accepted and is waiting to start.",
        processing: "Frames are being sampled and processed by the ANPR pipeline.",
        cancelling: "Cancellation was requested. The current frame may finish first.",
        cancelled: "This video job was cancelled.",
        failed: "Video processing failed.",
        completed: "Video processing completed. Results and the annotated MP4 are ready."
    };
    videoJobDescription.textContent =
        descriptions[job.status] || "Checking video job status.";

    const progress = job.progress || {};
    const totalFrames = Number(progress.total_frames);
    const processedFrames = Number(progress.frames_processed || 0);
    const sampledFrames = Number(progress.frames_sampled || 0);
    const percent = job.status === "completed"
        ? 100
        : Math.max(0, Math.min(100, Number(progress.percent || 0)));
    videoProgressBar.style.width = `${percent}%`;
    videoProgressTrack.setAttribute("aria-valuenow", String(Math.round(percent)));
    videoProgressPercent.textContent = `${Math.round(percent)}%`;
    videoProgressFrames.textContent = totalFrames > 0
        ? `${processedFrames.toLocaleString()} / ${totalFrames.toLocaleString()} frames · ${sampledFrames.toLocaleString()} sampled`
        : `${processedFrames.toLocaleString()} frames · ${sampledFrames.toLocaleString()} sampled`;

    if (job.error) {
        setVideoJobMessage(job.error, "error");
    } else if (job.status === "cancelled") {
        setVideoJobMessage("Temporary upload data was removed after cancellation.", "");
    } else if (!job.message) {
        setVideoJobMessage("", "");
    }

    const canCancel = ["queued", "processing"].includes(job.status);
    cancelVideoButton.hidden = !canCancel && job.status !== "cancelling";
    cancelVideoButton.disabled =
        isCancellingVideo || job.status === "cancelling";
    cancelVideoButton.textContent = job.status === "cancelling"
        ? "Cancellation requested"
        : "Cancel processing";
    updateVideoControls();
}

function formatVideoJobStatus(status) {
    const labels = {
        queued: "Queued",
        processing: "Processing",
        cancelling: "Cancelling",
        cancelled: "Cancelled",
        failed: "Failed",
        completed: "Completed"
    };
    return labels[status] || "Checking status";
}

async function loadVideoResults(job, signal = null) {
    if (!job?.job_id || job.status !== "completed") return false;

    videoResultsPanel.hidden = false;
    videoResultsError.hidden = true;
    const resultsUrl = job.results_url ||
        `/api/video/jobs/${encodeURIComponent(job.job_id)}/results`;

    try {
        const result = await requestVideoJSON(
            resolveVideoApiURL(resultsUrl),
            signal ? { signal } : {}
        );
        if (signal?.aborted) return false;

        const videoUrl = job.video_url ||
            `/api/video/jobs/${encodeURIComponent(job.job_id)}/video`;
        const resolvedVideoUrl = resolveVideoApiURL(videoUrl);
        annotatedVideoPlayer.src = resolvedVideoUrl;
        annotatedVideoPlayer.hidden = false;
        annotatedVideoPlayer.load();
        downloadVideoButton.href = resolvedVideoUrl;
        downloadVideoButton.download = `anpr-${job.job_id}.mp4`;
        downloadVideoButton.hidden = false;
        renderVideoResults(result);
        videoJobResult = result;
        return true;
    } catch (error) {
        if (signal?.aborted) return false;
        console.error("Video results error:", error);
        videoResultsPanel.hidden = false;
        videoResultsError.hidden = false;
        videoResultsErrorText.textContent =
            `${error.message} The job is complete; retry loading the results.`;
        return false;
    }
}

function resolveVideoApiURL(path) {
    const url = new URL(path, API_BASE);
    if (url.origin !== window.location.origin) {
        throw new Error("The video API returned a URL outside this application.");
    }
    return url.href;
}

function renderVideoResults(result) {
    const summary = result.summary || {};
    const vehicles = Array.isArray(result.vehicles) ? result.vehicles : [];
    const candidates = vehicles
        .map(vehicle => ({
            vehicle,
            plate: vehicle.selected_plate,
            text: String(vehicle.selected_plate?.recognized_text || "").trim()
        }))
        .filter(item => item.plate && item.text);
    const accepted = candidates.filter(item => {
        return (
            item.plate.status === "accepted" &&
            item.plate.format_valid === true
        );
    });
    const review = candidates.filter(item => !accepted.includes(item));
    const notRecognized = Math.max(0, vehicles.length - candidates.length);

    videoTrackedVehicleCount.textContent = String(
        summary.vehicles_tracked ?? vehicles.length
    );
    videoPlateObservationCount.textContent = String(
        summary.observations ??
        vehicles.reduce(
            (count, vehicle) => count + (vehicle.observations?.length || 0),
            0
        )
    );
    videoSelectedCandidateCount.textContent = String(candidates.length);
    videoAcceptedCount.textContent = String(accepted.length);
    videoReviewCount.textContent = String(review.length);
    videoNotRecognizedCount.textContent = String(notRecognized);
    videoVehicleCardCount.textContent = String(vehicles.length);

    const video = result.video || {};
    const dimensions = video.width && video.height
        ? `${video.width} × ${video.height}`
        : "Video";
    const duration = Number.isFinite(Number(video.duration_seconds))
        ? formatVideoDuration(Number(video.duration_seconds))
        : "";
    videoSummaryMetadata.textContent = [dimensions, duration]
        .filter(Boolean)
        .join(" · ");
    annotatedVideoMetadata.textContent = [
        "Annotated MP4",
        video.frames_sampled
            ? `${Number(video.frames_sampled).toLocaleString()} sampled frames`
            : ""
    ].filter(Boolean).join(" · ");

    videoVehicleResults.replaceChildren();
    if (!vehicles.length) {
        const empty = document.createElement("div");
        empty.className = "empty-result";
        empty.textContent = "No tracked vehicles were returned for this video.";
        videoVehicleResults.appendChild(empty);
        return;
    }

    vehicles.forEach(vehicle => {
        videoVehicleResults.appendChild(createVideoVehicleCard(vehicle));
    });
}

function createVideoVehicleCard(vehicle) {
    const card = document.createElement("article");
    card.className = "video-vehicle-card";

    const selected = vehicle.selected_plate;
    const text = String(selected?.recognized_text || "").trim();
    const accepted = Boolean(
        selected &&
        text &&
        selected.status === "accepted" &&
        selected.format_valid === true
    );
    const requiresReview = Boolean(selected && text && !accepted);
    const state = accepted
        ? "accepted"
        : (requiresReview ? "review-required" : "not-recognized");
    const stateLabel = accepted
        ? "Accepted"
        : (requiresReview ? "Review required" : "Not recognized");

    const heading = document.createElement("div");
    heading.className = "video-vehicle-card-header";
    const trackLabel = document.createElement("span");
    trackLabel.className = "video-track-label";
    trackLabel.textContent =
        `Track #${vehicle.track_id ?? "—"} · ${vehicle.vehicle_type || "Vehicle"}`;
    const badge = document.createElement("span");
    badge.className = `video-recognition-state ${state}`;
    badge.textContent = stateLabel;
    heading.append(trackLabel, badge);
    card.appendChild(heading);

    const selectedPlate = document.createElement("div");
    selectedPlate.className = "video-selected-plate";
    const label = document.createElement("span");
    label.className = "video-selected-plate-label";
    label.textContent = accepted
        ? "Validated registration"
        : (requiresReview ? "Unverified candidate" : "Registration result");
    const value = document.createElement("strong");
    value.className = "video-selected-plate-value";
    value.textContent = accepted
        ? text
        : (requiresReview ? text : "Not recognized");
    selectedPlate.append(label, value);

    const observationCount = Array.isArray(vehicle.observations)
        ? vehicle.observations.length
        : 0;
    const confidence = selected && Number.isFinite(Number(selected.confidence))
        ? `${(Number(selected.confidence) * 100).toFixed(1)}% OCR confidence`
        : "OCR confidence unavailable";
    const meta = document.createElement("div");
    meta.className = "video-vehicle-meta";
    meta.append(
        createVideoMetaChip(confidence),
        createVideoMetaChip(`${observationCount} observation${observationCount === 1 ? "" : "s"}`),
        createVideoMetaChip(
            `${(Number(vehicle.confidence || 0) * 100).toFixed(1)}% vehicle confidence`
        )
    );
    selectedPlate.appendChild(meta);
    card.appendChild(selectedPlate);

    if (observationCount) {
        const details = document.createElement("details");
        details.className = "video-observations";
        const summary = document.createElement("summary");
        summary.textContent = `Frame observations (${observationCount})`;
        details.appendChild(summary);

        const list = document.createElement("div");
        list.className = "video-observation-list";
        vehicle.observations.forEach(observation => {
            list.appendChild(createVideoObservation(observation));
        });
        details.appendChild(list);
        card.appendChild(details);
    }

    return card;
}

function createVideoObservation(observation) {
    const item = document.createElement("div");
    item.className = "video-observation-item";

    const rawText = String(observation.recognized_text || "").trim();
    const text = document.createElement("strong");
    text.textContent = rawText || "No text recognized";
    item.appendChild(text);

    const status = formatStatus(
        observation.validation_status || "not_recognized"
    );
    const timestamp = Number(observation.timestamp_seconds);
    const timeLabel = Number.isFinite(timestamp)
        ? `${timestamp.toFixed(2)}s`
        : `Frame ${observation.frame_index ?? "—"}`;
    const ocrConfidence = Number(observation.ocr_confidence);
    const confidenceLabel = Number.isFinite(ocrConfidence)
        ? `${(ocrConfidence * 100).toFixed(1)}% OCR`
        : "OCR confidence unavailable";
    const plateConfidence = Number(observation.plate_confidence);
    const detectionLabel = Number.isFinite(plateConfidence)
        ? `${(plateConfidence * 100).toFixed(1)}% plate detection`
        : "Plate confidence unavailable";

    const meta = document.createElement("p");
    meta.textContent = `${timeLabel} · ${status} · ${confidenceLabel} · ${detectionLabel}`;
    item.appendChild(meta);
    return item;
}

function createVideoMetaChip(text) {
    const chip = document.createElement("span");
    chip.className = "video-meta-chip";
    chip.textContent = text;
    return chip;
}

function clearVideoResults() {
    videoJobResult = null;
    videoResultsPanel.hidden = true;
    videoResultsError.hidden = true;
    annotatedVideoPlayer.pause();
    annotatedVideoPlayer.removeAttribute("src");
    annotatedVideoPlayer.load();
    annotatedVideoPlayer.hidden = true;
    downloadVideoButton.removeAttribute("href");
    downloadVideoButton.hidden = true;
    videoVehicleResults.replaceChildren();
}

function setVideoResultsError(message) {
    videoResultsPanel.hidden = false;
    videoResultsError.hidden = false;
    videoResultsErrorText.textContent = message;
}

function formatVideoFileSize(bytes) {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatVideoDuration(seconds) {
    const safeSeconds = Math.max(0, Math.floor(Number(seconds) || 0));
    const minutes = Math.floor(safeSeconds / 60);
    const remainingSeconds = safeSeconds % 60;
    return minutes
        ? `${minutes}m ${remainingSeconds}s`
        : `${remainingSeconds}s`;
}

function stopVideoPolling() {
    if (videoPollTimeout) {
        clearTimeout(videoPollTimeout);
        videoPollTimeout = null;
    }
    if (videoPollController) {
        const controller = videoPollController;
        videoPollController = null;
        controller.abort();
    }
}

function handleVideoVisibilityChange() {
    if (document.hidden) {
        stopVideoPolling();
    } else if (activeSectionId === "video") {
        resumeVideoJob();
    }
}

function handleVideoPageHide() {
    stopVideoPolling();
    stopLiveCamera();
    if (videoPreviewObjectUrl) {
        URL.revokeObjectURL(videoPreviewObjectUrl);
        videoPreviewObjectUrl = null;
    }
}


/* =========================================================
   LIVE CAMERA ANPR
========================================================= */

const liveCameraVideo = document.getElementById("liveCameraVideo");
const liveCameraFeed = document.getElementById("liveCameraFeed");
const liveCameraOverlay = document.getElementById("liveCameraOverlay");
const liveCameraCapture = document.getElementById("liveCameraCapture");
const liveCameraPlaceholder = document.getElementById("liveCameraPlaceholder");
const startLiveCameraButton = document.getElementById("startLiveCameraButton");
const stopLiveCameraButton = document.getElementById("stopLiveCameraButton");
const liveCameraStatus = document.getElementById("liveCameraStatus");
const liveCameraStateBadge = document.getElementById("liveCameraStateBadge");
const liveProcessingFps = document.getElementById("liveProcessingFps");
const liveInferenceLatency = document.getElementById("liveInferenceLatency");
const liveActiveTracks = document.getElementById("liveActiveTracks");
const livePlateObservations = document.getElementById("livePlateObservations");
const liveRecognitionCount = document.getElementById("liveRecognitionCount");
const liveRecognitionResults = document.getElementById("liveRecognitionResults");

let liveCameraStream = null;
let liveCameraSocket = null;
let liveCaptureTimer = null;
let liveCameraGeneration = 0;
let liveCameraStarting = false;
let liveCameraIntentionalStop = false;
let liveFrameInFlight = false;
let liveSamplingRateFps = 2.0;
let liveMaxFrameWidth = 640;
let liveMaxFrameHeight = 480;
let liveMaxFrameBytes = 2 * 1024 * 1024;
let liveCaptureContext = null;
let liveOverlayContext = null;

function initLiveCamera() {
    if (
        !liveCameraVideo ||
        !liveCameraFeed ||
        !liveCameraOverlay ||
        !liveCameraCapture ||
        !startLiveCameraButton ||
        !stopLiveCameraButton
    ) {
        return;
    }

    liveCaptureContext = liveCameraCapture.getContext("2d");
    liveOverlayContext = liveCameraOverlay.getContext("2d");
    startLiveCameraButton.addEventListener("click", startLiveCamera);
    stopLiveCameraButton.addEventListener("click", () => stopLiveCamera());
    document.addEventListener("visibilitychange", handleLiveVisibilityChange);
}

async function startLiveCamera() {
    if (liveCameraStarting || liveCameraStream || liveCameraSocket) return;

    liveCameraGeneration += 1;
    const generation = liveCameraGeneration;
    liveCameraStarting = true;
    liveCameraIntentionalStop = false;
    startLiveCameraButton.disabled = true;
    stopLiveCameraButton.disabled = false;
    resetLiveCameraMetrics();
    setLiveCameraState("REQUESTING ACCESS", "");
    setLiveCameraStatus(
        "Requesting camera permission. Allow access in your browser prompt.",
        ""
    );

    if (!navigator.mediaDevices?.getUserMedia) {
        finishLiveCameraFailure(
            generation,
            "This browser does not support camera access. Use a current browser over HTTPS or localhost."
        );
        return;
    }

    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            audio: false,
            video: {
                facingMode: { ideal: "environment" },
                width: { ideal: 640 },
                height: { ideal: 480 }
            }
        });

        if (generation !== liveCameraGeneration) {
            stream.getTracks().forEach(track => track.stop());
            return;
        }

        liveCameraStream = stream;
        liveCameraStarting = false;
        liveCameraVideo.srcObject = stream;
        await liveCameraVideo.play();

        if (generation !== liveCameraGeneration) return;

        liveCameraPlaceholder.hidden = true;
        const [videoTrack] = stream.getVideoTracks();
        if (videoTrack) {
            videoTrack.addEventListener("ended", () => {
                if (
                    generation === liveCameraGeneration &&
                    liveCameraStream
                ) {
                    stopLiveCamera(
                        "The camera stream ended. Start the camera again to reconnect.",
                        "error"
                    );
                }
            }, { once: true });
        }

        connectLiveCameraSocket(generation);
    } catch (error) {
        if (generation === liveCameraGeneration) {
            finishLiveCameraFailure(
                generation,
                describeCameraError(error)
            );
        }
    }
}

function connectLiveCameraSocket(generation) {
    let socketUrl;
    try {
        const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
        socketUrl = `${protocol}//${window.location.host}/api/live/ws`;
        liveCameraSocket = new WebSocket(socketUrl);
    } catch (error) {
        finishLiveCameraFailure(
            generation,
            `Unable to open the live ANPR connection: ${error.message}`
        );
        return;
    }

    const socket = liveCameraSocket;
    socket.binaryType = "blob";
    setLiveCameraState("CONNECTING", "");
    setLiveCameraStatus("Camera is ready. Connecting to the ANPR service.", "");

    socket.addEventListener("open", () => {
        if (generation !== liveCameraGeneration) return;
        setLiveCameraStatus("Connected. Waiting for the live session settings.", "active");
    });

    socket.addEventListener("message", event => {
        if (generation !== liveCameraGeneration) return;
        handleLiveCameraMessage(event.data, generation);
    });

    socket.addEventListener("error", () => {
        if (generation !== liveCameraGeneration) return;
        stopLiveCamera(
            "The live ANPR WebSocket failed. Check that the backend is running and try again.",
            "error"
        );
    });

    socket.addEventListener("close", event => {
        if (
            generation !== liveCameraGeneration ||
            liveCameraIntentionalStop
        ) {
            return;
        }
        const detail = event.code === 1013
            ? "The live ANPR service is at capacity. Try again shortly."
            : "The live ANPR connection closed. Start the camera to reconnect.";
        stopLiveCamera(detail, "error");
    });
}

function handleLiveCameraMessage(data, generation) {
    let message;
    try {
        message = JSON.parse(data);
    } catch (error) {
        liveFrameInFlight = false;
        setLiveCameraStatus(
            "Received an invalid response from the live ANPR service.",
            "error"
        );
        return;
    }

    if (message.type === "session_started") {
        liveSamplingRateFps = Number(message.sampling_rate_fps) || 2.0;
        liveMaxFrameWidth = Number(message.max_frame_width) || 640;
        liveMaxFrameHeight = Number(message.max_frame_height) || 480;
        liveMaxFrameBytes = Number(message.max_frame_bytes) || liveMaxFrameBytes;
        setLiveCameraState("CONNECTED", "active");
        setLiveCameraStatus(
            `Connected · sampling up to ${liveSamplingRateFps.toFixed(1)} FPS. Inference may run slower.`,
            "active"
        );
        startLiveFrameCapture(generation);
        return;
    }

    if (message.type === "error") {
        liveFrameInFlight = false;
        stopLiveCamera(message.message || "The live session could not be started.", "error");
        return;
    }

    if (message.type === "frame_skipped") {
        liveFrameInFlight = false;
        if (message.reason === "inference_busy") {
            setLiveCameraStatus(
                "Another ANPR request is using the model. Waiting for the next available frame.",
                "warning"
            );
        }
        return;
    }

    if (message.type === "frame_error") {
        liveFrameInFlight = false;
        setLiveCameraStatus(
            message.message || "A camera frame could not be processed.",
            "warning"
        );
        return;
    }

    if (message.type === "frame_result") {
        liveFrameInFlight = false;
        drawLiveCameraOverlay(message);
        updateLiveCameraMetrics(message);
        renderLiveRecognitions(message.recognitions || []);
        setLiveCameraState("PROCESSING", "active");
        setLiveCameraStatus(
            "Camera connected. Results update as sampled frames finish processing.",
            "active"
        );
    }
}

function startLiveFrameCapture(generation) {
    if (liveCaptureTimer) clearInterval(liveCaptureTimer);
    const interval = Math.max(
        250,
        Math.ceil(1000 / Math.max(0.1, liveSamplingRateFps))
    );
    liveCaptureTimer = setInterval(
        () => captureAndSendLiveFrame(generation),
        interval
    );
}

function captureAndSendLiveFrame(generation) {
    if (
        generation !== liveCameraGeneration ||
        !liveCameraStream ||
        !liveCameraSocket ||
        liveCameraSocket.readyState !== WebSocket.OPEN ||
        liveFrameInFlight ||
        liveCameraSocket.bufferedAmount > liveMaxFrameBytes
    ) {
        return;
    }

    const sourceWidth = liveCameraVideo.videoWidth;
    const sourceHeight = liveCameraVideo.videoHeight;
    if (!sourceWidth || !sourceHeight || !liveCaptureContext) return;

    const scale = Math.min(
        1,
        liveMaxFrameWidth / sourceWidth,
        liveMaxFrameHeight / sourceHeight
    );
    const width = Math.max(1, Math.round(sourceWidth * scale));
    const height = Math.max(1, Math.round(sourceHeight * scale));

    if (
        liveCameraCapture.width !== width ||
        liveCameraCapture.height !== height
    ) {
        liveCameraCapture.width = width;
        liveCameraCapture.height = height;
        liveCameraOverlay.width = width;
        liveCameraOverlay.height = height;
        liveCameraFeed.style.aspectRatio = `${width} / ${height}`;
    }

    // Keep inference frames in the same natural orientation as the preview.
    liveCaptureContext.save();
    liveCaptureContext.translate(width, 0);
    liveCaptureContext.scale(-1, 1);
    liveCaptureContext.drawImage(liveCameraVideo, 0, 0, width, height);
    liveCaptureContext.restore();
    liveFrameInFlight = true;

    liveCameraCapture.toBlob(blob => {
        if (
            generation !== liveCameraGeneration ||
            !liveCameraSocket ||
            liveCameraSocket.readyState !== WebSocket.OPEN
        ) {
            liveFrameInFlight = false;
            return;
        }
        if (!blob) {
            liveFrameInFlight = false;
            setLiveCameraStatus("The browser could not encode a camera frame.", "warning");
            return;
        }
        if (blob.size > liveMaxFrameBytes) {
            liveFrameInFlight = false;
            setLiveCameraStatus(
                "Camera frame exceeds the configured size limit. Lower the camera resolution and retry.",
                "warning"
            );
            return;
        }
        try {
            liveCameraSocket.send(blob);
        } catch (error) {
            liveFrameInFlight = false;
            stopLiveCamera(
                `Unable to send a camera frame: ${error.message}`,
                "error"
            );
        }
    }, "image/jpeg", 0.78);
}

function drawLiveCameraOverlay(message) {
    if (!liveOverlayContext || !liveCameraOverlay.width) return;

    const overlay = liveCameraOverlay;
    const context = liveOverlayContext;
    context.clearRect(0, 0, overlay.width, overlay.height);

    const frameWidth = Number(message.frame?.width) || overlay.width;
    const frameHeight = Number(message.frame?.height) || overlay.height;
    const scaleX = overlay.width / frameWidth;
    const scaleY = overlay.height / frameHeight;

    (message.vehicles || []).forEach(vehicle => {
        const box = vehicle.bbox || {};
        const selected = vehicle.selected_plate;
        const status = selected?.validation_status;
        const color = status === "accepted"
            ? "#36d399"
            : status === "review_required"
                ? "#f5b942"
                : "#56b4ff";
        const x = Number(box.x1) * scaleX;
        const y = Number(box.y1) * scaleY;
        const width = (Number(box.x2) - Number(box.x1)) * scaleX;
        const height = (Number(box.y2) - Number(box.y1)) * scaleY;
        if (![x, y, width, height].every(Number.isFinite) || width <= 0 || height <= 0) {
            return;
        }

        const trackLabel = status === "accepted"
            ? `ID ${vehicle.track_id} · ${selected.recognized_text}`
            : status === "review_required"
                ? `ID ${vehicle.track_id} · REVIEW REQUIRED`
                : `ID ${vehicle.track_id} · ${vehicle.vehicle_type}`;
        drawLiveBox(context, x, y, width, height, color, trackLabel);

        (vehicle.license_plates || []).forEach(plate => {
            const plateBox = plate.bbox || {};
            const px = Number(plateBox.x1) * scaleX;
            const py = Number(plateBox.y1) * scaleY;
            const pw = (Number(plateBox.x2) - Number(plateBox.x1)) * scaleX;
            const ph = (Number(plateBox.y2) - Number(plateBox.y1)) * scaleY;
            if (![px, py, pw, ph].every(Number.isFinite) || pw <= 0 || ph <= 0) {
                return;
            }
            drawLiveBox(context, px, py, pw, ph, color, "PLATE");
        });
    });
}

function drawLiveBox(context, x, y, width, height, color, label) {
    context.save();
    context.strokeStyle = color;
    context.lineWidth = Math.max(2, context.canvas.width / 320);
    context.strokeRect(x, y, width, height);
    context.font = "bold 12px Arial";
    const labelWidth = context.measureText(label).width + 10;
    const labelY = Math.max(0, y - 22);
    context.fillStyle = color;
    context.fillRect(x, labelY, labelWidth, 20);
    context.fillStyle = "#07111c";
    context.fillText(label, x + 5, labelY + 14);
    context.restore();
}

function updateLiveCameraMetrics(message) {
    const summary = message.summary || {};
    liveProcessingFps.textContent = Number(message.processing_fps) > 0
        ? `${Number(message.processing_fps).toFixed(1)}`
        : "Measuring";
    liveInferenceLatency.textContent =
        `${Number(message.inference_latency_ms || 0).toFixed(0)} ms`;
    liveActiveTracks.textContent = String(summary.active_tracks || 0);
    livePlateObservations.textContent = String(
        summary.plate_observations || 0
    );
}

function renderLiveRecognitions(recognitions) {
    const recentRecognitions = [...recognitions]
        .sort((first, second) =>
            Number(second.last_seen_frame) - Number(first.last_seen_frame)
        )
        .slice(0, 16);
    liveRecognitionCount.textContent = String(recentRecognitions.length);

    if (!recentRecognitions.length) {
        const empty = document.createElement("div");
        empty.className = "empty-result";
        empty.textContent =
            "No vehicles are currently tracked. Results appear when a vehicle is detected.";
        liveRecognitionResults.replaceChildren(empty);
        return;
    }

    const cards = recentRecognitions.map(recognition => {
        const card = document.createElement("article");
        card.className = "live-recognition-card";

        const header = document.createElement("div");
        header.className = "live-recognition-card-header";
        const track = document.createElement("strong");
        track.textContent = `Track ${recognition.track_id}`;
        const vehicleType = document.createElement("span");
        vehicleType.className = "live-recognition-kind";
        vehicleType.textContent = recognition.vehicle_type || "vehicle";
        header.append(track, vehicleType);

        const selected = recognition.selected_plate;
        const status = selected?.validation_status;
        const plate = document.createElement("p");
        const statusBadge = document.createElement("span");
        statusBadge.className = "live-recognition-status";

        if (selected && status === "accepted") {
            plate.className = "live-recognition-plate";
            plate.textContent = selected.recognized_text;
            statusBadge.classList.add("is-accepted");
            statusBadge.textContent = "Accepted";
        } else if (selected && status === "review_required") {
            plate.className = "live-recognition-plate is-review";
            plate.textContent =
                `Review required · OCR candidate: ${selected.recognized_text}`;
            statusBadge.classList.add("is-review");
            statusBadge.textContent = "Review required";
        } else {
            plate.className = "live-recognition-plate is-empty";
            plate.textContent = "Not recognized";
            statusBadge.textContent = "Not recognized";
        }

        const meta = document.createElement("div");
        meta.className = "live-recognition-meta";
        const confidence = document.createElement("span");
        confidence.textContent =
            `Vehicle ${(Number(recognition.confidence || 0) * 100).toFixed(1)}%`;
        const observationCount = document.createElement("span");
        observationCount.textContent =
            `${Number(recognition.observation_count || 0)} plate observations`;
        meta.append(confidence, observationCount);

        if (selected) {
            const ocrConfidence = document.createElement("span");
            ocrConfidence.textContent =
                `OCR ${(Number(selected.confidence || 0) * 100).toFixed(1)}%`;
            meta.appendChild(ocrConfidence);
        }

        const footer = document.createElement("div");
        footer.className = "live-recognition-meta";
        footer.appendChild(statusBadge);
        card.append(header, plate, meta, footer);
        return card;
    });

    liveRecognitionResults.replaceChildren(...cards);
}

function resetLiveCameraMetrics() {
    liveProcessingFps.textContent = "--";
    liveInferenceLatency.textContent = "--";
    liveActiveTracks.textContent = "0";
    livePlateObservations.textContent = "0";
    liveRecognitionCount.textContent = "0";
    const empty = document.createElement("div");
    empty.className = "empty-result";
    empty.textContent =
        "Recognition results will appear when a vehicle is detected.";
    liveRecognitionResults.replaceChildren(empty);
    if (liveOverlayContext && liveCameraOverlay.width) {
        liveOverlayContext.clearRect(
            0,
            0,
            liveCameraOverlay.width,
            liveCameraOverlay.height
        );
    }
}

function setLiveCameraState(label, tone) {
    liveCameraStateBadge.textContent = label;
    liveCameraStateBadge.className = "live-state-badge";
    if (tone) liveCameraStateBadge.classList.add(`is-${tone}`);
}

function setLiveCameraStatus(message, tone) {
    liveCameraStatus.textContent = message;
    liveCameraStatus.className = "live-camera-status";
    if (tone) liveCameraStatus.classList.add(`is-${tone}`);
}

function finishLiveCameraFailure(generation, message) {
    if (generation !== liveCameraGeneration) return;
    stopLiveCamera(message, "error");
}

function describeCameraError(error) {
    switch (error?.name) {
        case "NotAllowedError":
        case "PermissionDeniedError":
            return "Camera permission was denied. Allow camera access in the browser settings and try again.";
        case "NotFoundError":
        case "DevicesNotFoundError":
            return "No camera was found. Connect a camera and try again.";
        case "NotReadableError":
        case "TrackStartError":
            return "The camera is unavailable or already in use by another application.";
        case "OverconstrainedError":
            return "The camera cannot provide a supported video mode.";
        case "SecurityError":
            return "Camera access requires HTTPS or localhost.";
        default:
            return `Unable to start the camera: ${error?.message || "unknown browser error"}`;
    }
}

function handleLiveVisibilityChange() {
    if (document.hidden && liveCameraStream) {
        stopLiveCamera(
            "Camera stopped because this page is no longer visible.",
            "warning"
        );
    }
}

function stopLiveCamera(message = null, tone = "") {
    const hadSession = Boolean(
        liveCameraStarting ||
        liveCameraStream ||
        liveCameraSocket
    );
    if (!hadSession) return;

    liveCameraGeneration += 1;
    liveCameraIntentionalStop = true;
    liveCameraStarting = false;
    liveFrameInFlight = false;

    if (liveCaptureTimer) {
        clearInterval(liveCaptureTimer);
        liveCaptureTimer = null;
    }
    if (liveCameraSocket) {
        const socket = liveCameraSocket;
        liveCameraSocket = null;
        if (
            socket.readyState === WebSocket.OPEN ||
            socket.readyState === WebSocket.CONNECTING
        ) {
            socket.close(1000, "Camera stopped");
        }
    }
    if (liveCameraStream) {
        liveCameraStream.getTracks().forEach(track => track.stop());
        liveCameraStream = null;
    }

    liveCameraVideo.srcObject = null;
    liveCameraPlaceholder.hidden = false;
    liveCameraOverlay.width = 0;
    liveCameraOverlay.height = 0;
    liveCameraCapture.width = 0;
    liveCameraCapture.height = 0;
    liveCameraFeed.style.aspectRatio = "4 / 3";
    startLiveCameraButton.disabled = false;
    stopLiveCameraButton.disabled = true;
    setLiveCameraState(tone === "error" ? "ERROR" : "OFFLINE", tone);
    setLiveCameraStatus(
        message || "Camera is off. Select Start Camera to request permission.",
        tone
    );

    if (tone === "error") {
        resetLiveCameraMetrics();
    }
}
