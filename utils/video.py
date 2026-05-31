from collections.abc import Generator

import cv2
import numpy as np


def iter_frames(video_path: str) -> Generator[np.ndarray, None, None]:
    cap = cv2.VideoCapture(video_path)
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield frame
    finally:
        cap.release()


def frame_to_detection_dicts(result) -> list[dict]:
    dicts = []
    boxes = result.boxes
    for i in range(len(boxes.xyxy)):
        x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[i]]
        dicts.append({
            "class": result.names[int(boxes.cls[i])],
            "confidence": float(boxes.conf[i]),
            "box": [x1, y1, x2, y2],
        })
    return dicts
