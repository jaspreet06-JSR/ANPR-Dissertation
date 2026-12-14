from pathlib import Path

from app.services.plate_recognition_service import (
    PlateRecognitionService,
)


def main():

    project_root = (
        Path(__file__).resolve().parents[1]
    )

    # Check both possible image locations.
    possible_paths = [
        project_root
        / "data"
        / "plate_samples"
        / "individual"
        / "plate_01.jpg",

        project_root
        / "data"
        / "plate_samples"
        / "plate_01.jpg",
    ]

    plate_path = next(
        (
            path
            for path in possible_paths
            if path.is_file()
        ),
        None,
    )

    if plate_path is None:
        print("ERROR: Test plate image not found.")

        print("\nChecked locations:")

        for path in possible_paths:
            print(f"  - {path}")

        return

    service = PlateRecognitionService(
        minimum_confidence=0.60
    )

    print("\nINTEGRATED PLATE RECOGNITION TEST")
    print("=" * 55)
    print(f"Image: {plate_path}")
    print("\nRunning OCR and validation...")

    result = service.recognize_plate(
        plate_path
    )

    print("\nRECOGNITION RESULT")
    print("=" * 55)

    print(f"Raw text: {result['raw_text']}")

    print(
        f"Normalized text: "
        f"{result['recognized_text']}"
    )

    print(
        f"Confidence: "
        f"{result['confidence_percent']}%"
    )

    print(
        f"Format valid: "
        f"{result['format_valid']}"
    )

    print(f"Status: {result['status']}")
    print(f"Reason: {result['reason']}")
    print(f"Model: {result['model']}")


if __name__ == "__main__":
    main()