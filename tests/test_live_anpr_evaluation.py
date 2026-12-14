import unittest

import numpy as np

from app.models.plate_detector import PlateDetector
from scripts.evaluate_live_anpr import (
    box_iou,
    match_detections,
    resize_for_live_input,
)
from scripts.evaluate_live_pipeline import (
    _match_counts,
    deduplicate_plate_detections,
)


class PlateEvaluationTests(unittest.TestCase):
    def test_detector_defaults_remain_unchanged_and_live_options_are_optional(self):
        class FakeModel:
            def __call__(self, image, **options):
                self.options = options
                return []

        detector = PlateDetector.__new__(PlateDetector)
        detector.model = FakeModel()
        detector.confidence_threshold = 0.25
        image = np.zeros((32, 64, 3), dtype=np.uint8)

        self.assertEqual(detector.detect(image), [])
        self.assertEqual(
            detector.model.options,
            {"conf": 0.25, "verbose": False},
        )

        detector.detect(
            image,
            confidence_threshold=0.60,
            image_size=960,
        )
        self.assertEqual(
            detector.model.options,
            {"conf": 0.60, "verbose": False, "imgsz": 960},
        )

    def test_box_iou_uses_intersection_over_union(self):
        first = {"x1": 0, "y1": 0, "x2": 10, "y2": 10}
        second = {"x1": 5, "y1": 0, "x2": 15, "y2": 10}

        self.assertAlmostEqual(box_iou(first, second), 1 / 3)

    def test_duplicate_predictions_match_ground_truth_only_once(self):
        truth = [{"x1": 0, "y1": 0, "x2": 20, "y2": 10}]
        predictions = [
            {
                "confidence": 0.9,
                "bbox": {"x1": 0, "y1": 0, "x2": 20, "y2": 10},
            },
            {
                "confidence": 0.8,
                "bbox": {"x1": 1, "y1": 1, "x2": 19, "y2": 9},
            },
        ]

        self.assertEqual(
            match_detections(truth, predictions, 0.5),
            {
                "true_positives": 1,
                "false_positives": 1,
                "false_negatives": 0,
            },
        )

    def test_unmatched_ground_truth_and_false_positive_are_counted(self):
        truth = [{"x1": 50, "y1": 50, "x2": 70, "y2": 60}]
        predictions = [
            {
                "confidence": 0.7,
                "bbox": {"x1": 0, "y1": 0, "x2": 10, "y2": 10},
            }
        ]

        self.assertEqual(
            match_detections(truth, predictions, 0.5),
            {
                "true_positives": 0,
                "false_positives": 1,
                "false_negatives": 1,
            },
        )

    def test_live_resize_preserves_aspect_ratio_and_returns_scales(self):
        image = np.zeros((960, 1920, 3), dtype=np.uint8)

        resized, scale_x, scale_y = resize_for_live_input(
            image,
            max_width=640,
            max_height=480,
        )

        self.assertEqual(resized.shape[:2], (320, 640))
        self.assertAlmostEqual(scale_x, 1 / 3)
        self.assertAlmostEqual(scale_y, 1 / 3)

    def test_live_resize_requires_both_dimension_limits(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)

        with self.assertRaises(ValueError):
            resize_for_live_input(image, max_width=640)

    def test_pipeline_metrics_match_duplicate_predictions_once(self):
        truth = [{"x1": 10, "y1": 10, "x2": 30, "y2": 20}]
        predictions = [
            {
                "confidence": 0.9,
                "bbox": {"x1": 10, "y1": 10, "x2": 30, "y2": 20},
            },
            {
                "confidence": 0.8,
                "bbox": {"x1": 11, "y1": 10, "x2": 31, "y2": 20},
            },
        ]

        self.assertEqual(
            _match_counts(truth, predictions, 0.5),
            (1, 1, 0),
        )

    def test_live_plate_deduplication_keeps_highest_confidence_overlap(self):
        plates = [
            {
                "confidence": 0.8,
                "bbox": {"x1": 0, "y1": 0, "x2": 20, "y2": 10},
            },
            {
                "confidence": 0.9,
                "bbox": {"x1": 1, "y1": 0, "x2": 21, "y2": 10},
            },
        ]

        kept = deduplicate_plate_detections(plates, 0.5)

        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["confidence"], 0.9)


if __name__ == "__main__":
    unittest.main()
