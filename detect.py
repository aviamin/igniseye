import argparse
import cv2
import yaml
from pathlib import Path
from ultralytics import YOLO
from utils.annotate import draw_detections
from utils.video import iter_frames, frame_to_detection_dicts


def load_config(path="config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def detect(video_path: str, output_path: str, config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    weights = cfg["model"]["weights"]
    if not Path(weights).exists():
        raise FileNotFoundError(
            f"Model weights not found at '{weights}'. "
            "Train the model first and copy best.pt to models/best.pt"
        )
    model = YOLO(weights)
    conf_threshold = cfg["model"]["confidence_threshold"]

    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.release()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    try:
        for i, frame in enumerate(iter_frames(video_path)):
            results = model.predict(frame, conf=conf_threshold, verbose=False)
            detections = frame_to_detection_dicts(results[0])
            annotated = draw_detections(frame, detections)
            writer.write(annotated)
            if i % 30 == 0:
                print(f"Frame {i}: {len(detections)} detection(s)")
    finally:
        writer.release()

    print(f"Saved annotated video to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PyroSight inference on a video file.")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--output", default="results/output.mp4", help="Path to save annotated video")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    detect(args.video, args.output, args.config)
