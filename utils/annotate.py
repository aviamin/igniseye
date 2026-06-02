import cv2
import numpy as np

_CLASS_COLORS = {
    "fire": (0, 0, 255),
    "smoke": (0, 128, 255),
}


def get_class_color(class_name: str) -> tuple[int, int, int]:
    return _CLASS_COLORS.get(class_name, (255, 255, 255))


def draw_detections(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    out = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    font_thickness = 2
    box_thickness = 3
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = det["class"]
        conf = det["confidence"]
        color = get_class_color(label)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, box_thickness)
        text = f"{label} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)
        label_y = max(y1 - 4, th + 4)
        cv2.rectangle(out, (x1, label_y - th - baseline - 2), (x1 + tw + 2, label_y + baseline), color, -1)
        cv2.putText(out, text, (x1 + 1, label_y - baseline), font, font_scale, (0, 0, 0), font_thickness)
    return out
