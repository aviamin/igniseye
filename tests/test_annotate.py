import numpy as np
from utils.annotate import draw_detections, get_class_color


def blank_frame(h=480, w=640):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_get_class_color_fire():
    assert get_class_color("fire") == (0, 0, 255)


def test_get_class_color_smoke():
    assert get_class_color("smoke") == (0, 128, 255)


def test_get_class_color_unknown_returns_white():
    assert get_class_color("unknown") == (255, 255, 255)


def test_draw_detections_returns_same_shape():
    frame = blank_frame()
    dets = [{"class": "fire", "confidence": 0.91, "box": [100, 100, 200, 200]}]
    result = draw_detections(frame, dets)
    assert result.shape == frame.shape


def test_draw_detections_empty_list():
    frame = blank_frame()
    result = draw_detections(frame, [])
    assert result.shape == frame.shape
    assert np.array_equal(result, frame)


def test_draw_detections_does_not_mutate_input():
    frame = blank_frame()
    original = frame.copy()
    draw_detections(frame, [{"class": "fire", "confidence": 0.85, "box": [50, 50, 150, 150]}])
    np.testing.assert_array_equal(frame, original)


def test_draw_detections_modifies_pixels():
    frame = blank_frame()
    dets = [{"class": "fire", "confidence": 0.91, "box": [100, 100, 200, 200]}]
    result = draw_detections(frame, dets)
    assert not np.array_equal(result, frame)
