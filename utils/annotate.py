import cv2
import numpy as np

_CLASS_COLORS = {
    "fire": (0, 0, 255),
    "smoke": (0, 128, 255),
}


def get_class_color(class_name: str) -> tuple:
    return _CLASS_COLORS.get(class_name, (255, 255, 255))


def draw_detections(frame: np.ndarray, detections: list) -> np.ndarray:
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = det["class"]
        conf = det["confidence"]
        color = get_class_color(label)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        cv2.putText(out, text, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return out
