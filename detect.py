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
    model = YOLO(cfg["model"]["weights"])
    conf_threshold = cfg["model"]["confidence_threshold"]

    first_frame = next(iter_frames(video_path))
    h, w = first_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, 25, (w, h))

    for i, frame in enumerate(iter_frames(video_path)):
        results = model.predict(frame, conf=conf_threshold, verbose=False)
        detections = frame_to_detection_dicts(results[0])
        annotated = draw_detections(frame, detections)
        writer.write(annotated)
        if i % 30 == 0:
            print(f"Frame {i}: {len(detections)} detection(s)")

    writer.release()
    print(f"Saved annotated video to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PyroSight inference on a video file.")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--output", default="results/output.mp4", help="Path to save annotated video")
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    detect(args.video, args.output)
