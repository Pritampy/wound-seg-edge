"""Run wound segmentation on an image, folder, or webcam using .pt or .onnx weights."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO11-seg wound detection inference.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("models/best.onnx"),
        help="Path to .onnx or .pt model.",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Image path, directory, video path, or '0' for webcam.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--show", action="store_true", help="Display results in a window.")
    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Weights file not found: {args.weights}")

    model = YOLO(str(args.weights))
    model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        show=args.show,
        project="runs/predict",
        name="wound",
        exist_ok=True,
    )
    print("Predictions saved under runs/predict/wound")


if __name__ == "__main__":
    main()
