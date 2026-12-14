from app.models.vehicle_detector import VehicleDetector
from app.models.plate_detector import PlateDetector

from app.services.plate_quality_service import (
    PlateQualityService
)

from app.services.plate_enhancement_service import (
    PlateEnhancementService
)

from app.services.plate_visibility_service import (
    PlateVisibilityService
)

from app.services.plate_recognition_service import (
    PlateRecognitionService
)


class InferenceService:
    """
    Central inference service for the ANPR system.

    Handles:
        - Vehicle detection
        - License plate detection
        - Plate quality analysis
        - Plate enhancement
        - Plate visibility analysis
        - OCR recognition and validation
    """

    def __init__(self):

        self.vehicle_detector = (
            VehicleDetector()
        )

        self.plate_detector = (
            PlateDetector()
        )

        self.plate_quality_service = (
            PlateQualityService()
        )

        self.plate_enhancement_service = (
            PlateEnhancementService()
        )

        self.plate_visibility_service = (
            PlateVisibilityService()
        )

        self.plate_recognition_service = (
            PlateRecognitionService()
        )

    def detect_vehicles(self, image):

        return self.vehicle_detector.detect(
            image
        )

    def detect_plates(
        self,
        image,
        confidence_threshold=None,
        iou_threshold=None,
        image_size=None,
    ):
        options = {}
        if confidence_threshold is not None:
            options["confidence_threshold"] = confidence_threshold
        if iou_threshold is not None:
            options["iou_threshold"] = iou_threshold
        if image_size is not None:
            options["image_size"] = image_size
        return self.plate_detector.detect(image, **options)

    def analyze_plate_quality(
        self,
        plate_image
    ):

        return self.plate_quality_service.analyze(
            plate_image
        )

    def enhance_plate(self, plate_image):

        return self.plate_enhancement_service.enhance(
            plate_image
        )

    def analyze_plate_visibility(
        self,
        plate_image,
        bbox=None,
        parent_shape=None
    ):

        return self.plate_visibility_service.analyze(
            plate_image,
            bbox=bbox,
            parent_shape=parent_shape
        )

    def recognize_plate(self, plate_image):

        return self.plate_recognition_service.recognize_plate(
            plate_image
        )