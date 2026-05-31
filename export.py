import argparse
from ultralytics import YOLO


def export(weights: str, fmt: str, int8: bool):
    model = YOLO(weights)
    model.export(format=fmt, int8=int8)
    print(f"Exported to {fmt} (int8={int8})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export PyroSight model for deployment.")
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--format", default="tflite", choices=["tflite", "onnx", "coreml"])
    parser.add_argument("--int8", action="store_true", help="INT8 quantization (smaller, faster on Pi)")
    args = parser.parse_args()
    export(args.weights, args.format, args.int8)
