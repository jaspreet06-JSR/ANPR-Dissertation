
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.services.ocr_service import OCRService
from app.services.ocr_validation_service import (
    OCRValidationService,
)


class PlateRecognitionService:
    """
    Integrates TrOCR recognition with Indian number plate
    validation.

    Supported inputs:
        - PIL images
        - OpenCV NumPy arrays
        - Image paths
        - Dictionaries containing multiple image variants
    """

    def __init__(
        self,
        minimum_confidence: float = 0.60,
    ):
        self.ocr_service = OCRService()

        self.validation_service = OCRValidationService(
            minimum_confidence=minimum_confidence
        )

    # --------------------------------------------------
    # IMAGE CONVERSION
    # --------------------------------------------------

    def _to_pil_image(self, image: Any) -> Image.Image:
        """
        Convert supported image inputs into RGB PIL images.
        """

        if image is None:
            raise ValueError("Plate image is empty.")

        # Image path
        if isinstance(image, (str, Path)):
            image_path = Path(image)

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Plate image not found: {image_path}"
                )

            with Image.open(image_path) as source:
                return source.convert("RGB")

        # PIL image
        if isinstance(image, Image.Image):
            return image.convert("RGB")

        # OpenCV NumPy array
        if isinstance(image, np.ndarray):

            if image.size == 0:
                raise ValueError(
                    "Plate image contains no pixels."
                )

            if image.ndim == 2:
                rgb_image = cv2.cvtColor(
                    image,
                    cv2.COLOR_GRAY2RGB
                )

            elif image.ndim == 3 and image.shape[2] == 3:
                rgb_image = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

            elif image.ndim == 3 and image.shape[2] == 4:
                rgb_image = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGRA2RGB
                )

            else:
                raise ValueError(
                    f"Unsupported NumPy image shape: {image.shape}"
                )

            return Image.fromarray(rgb_image)

        raise TypeError(
            "Image must be a PIL image, NumPy array, "
            "image path, or dictionary of image variants."
        )

    # --------------------------------------------------
    # OCR AND VALIDATION
    # --------------------------------------------------

    def _recognize_and_validate(
        self,
        image: Image.Image,
        variant: str = "original",
    ) -> dict:
        """
        Recognize and validate one image candidate.
        """

        ocr_result = self.ocr_service.recognize(image)

        if not isinstance(ocr_result, dict):
            raise TypeError(
                "OCRService.recognize() must return a dictionary."
            )

        raw_text = ocr_result.get("text", "")

        confidence = float(
            ocr_result.get("confidence") or 0.0
        )

        validation = self.validation_service.validate(
            text=raw_text,
            confidence=confidence,
        )

        return {
            "raw_text": raw_text,
            "recognized_text": validation["normalized_text"],
            "confidence": validation["confidence"],
            "confidence_percent": validation["confidence_percent"],
            "format_valid": validation["format_valid"],
            "status": validation["status"],
            "reason": validation["reason"],
            "model": ocr_result.get(
                "model",
                self.ocr_service.model_name,
            ),
            "variant": variant,
        }

    # --------------------------------------------------
    # BEST CANDIDATE SELECTION
    # --------------------------------------------------

    @staticmethod
    def _select_best_candidate(candidates: list) -> dict:
        """
        Prefer accepted, format-valid candidates.

        Within the same validation category, select the
        candidate with the highest OCR confidence.
        """

        if not candidates:
            raise ValueError(
                "No OCR candidates were successfully processed."
            )

        return max(
            candidates,
            key=lambda item: (
                item["status"] == "accepted",
                item["format_valid"],
                item["confidence"],
            ),
        )

    # --------------------------------------------------
    # MAIN RECOGNITION METHOD
    # --------------------------------------------------

    def recognize_plate(
        self,
        image: Any,
    ) -> dict:
        """
        Recognize and validate a license plate.

        Accepts one image or a dictionary of image variants.
        """

        candidate_images = {}

        # Multiple image variants
        if isinstance(image, dict):

            if not image:
                raise ValueError(
                    "No image candidates were provided."
                )

            for name, candidate in image.items():
                candidate_images[str(name)] = (
                    self._to_pil_image(candidate)
                )

        # Single image
        else:
            candidate_images["original"] = (
                self._to_pil_image(image)
            )

        # Run OCR on all candidates
        if len(candidate_images) == 1:

            variant, pil_image = next(
                iter(candidate_images.items())
            )

            ocr_results = [
                self._recognize_and_validate(
                    pil_image,
                    variant=variant,
                )
            ]

        else:

            pil_results = self.ocr_service.recognize_candidates(
                candidate_images
            )

            ocr_results = []

            for result in pil_results:

                if result.get("error"):
                    continue

                raw_text = result.get("text", "")
                confidence = float(
                    result.get("confidence") or 0.0
                )

                validation = self.validation_service.validate(
                    text=raw_text,
                    confidence=confidence,
                )

                ocr_results.append({
                    "raw_text": raw_text,
                    "recognized_text": validation["normalized_text"],
                    "confidence": validation["confidence"],
                    "confidence_percent": validation["confidence_percent"],
                    "format_valid": validation["format_valid"],
                    "status": validation["status"],
                    "reason": validation["reason"],
                    "model": result.get(
                        "model",
                        self.ocr_service.model_name,
                    ),
                    "variant": result.get("variant"),
                })

        # Select best validated candidate
        best_result = self._select_best_candidate(
            ocr_results
        )

        # Preserve existing response fields and add
        # candidate information for diagnostics.
        return {
            "success": True,
            "raw_text": best_result["raw_text"],
            "recognized_text": best_result["recognized_text"],
            "confidence": best_result["confidence"],
            "confidence_percent": best_result["confidence_percent"],
            "format_valid": best_result["format_valid"],
            "status": best_result["status"],
            "reason": best_result["reason"],
            "model": best_result["model"],
            "selected_variant": best_result["variant"],
            "candidates": ocr_results,
        }
