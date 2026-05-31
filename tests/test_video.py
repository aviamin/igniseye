import numpy as np
import cv2
import os
import tempfile
from utils.video import iter_frames, frame_to_detection_dicts


def make_test_video(path, n_frames=5, w=640, h=480):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    for _ in range(n_frames):
        writer.write(np.zeros((h, w, 3), dtype=np.uint8))
    writer.release()


def test_iter_frames_yields_correct_count():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        path = f.name
    make_test_video(path, n_frames=5)
    try:
        frames = list(iter_frames(path))
        assert len(frames) == 5
    finally:
        os.unlink(path)


def test_iter_frames_yields_numpy_arrays():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        path = f.name
    make_test_video(path, n_frames=3)
    try:
        frames = list(iter_frames(path))
        assert all(isinstance(f, np.ndarray) for f in frames)
    finally:
        os.unlink(path)


def test_frame_to_detection_dicts_structure():
    class MockBox:
        xyxy = [np.array([10.0, 20.0, 100.0, 200.0])]
        conf = [np.float32(0.87)]
        cls = [np.float32(0)]

    class MockResult:
        boxes = MockBox()
        names = {0: "fire", 1: "smoke"}

    dicts = frame_to_detection_dicts(MockResult())
    assert len(dicts) == 1
    assert dicts[0]["class"] == "fire"
    assert abs(dicts[0]["confidence"] - 0.87) < 0.01
    assert dicts[0]["box"] == [10, 20, 100, 200]


def test_frame_to_detection_dicts_empty():
    class MockBox:
        xyxy = []
        conf = []
        cls = []

    class MockResult:
        boxes = MockBox()
        names = {0: "fire", 1: "smoke"}

    dicts = frame_to_detection_dicts(MockResult())
    assert dicts == []
