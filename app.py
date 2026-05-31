import os
import uuid
import cv2
import yaml
from pathlib import Path
from flask import Flask, render_template, request, Response, redirect, url_for, jsonify
from ultralytics import YOLO
from utils.annotate import draw_detections
from utils.video import iter_frames, frame_to_detection_dicts

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov"}


def create_app(testing=False):
    app = Flask(__name__)
    app.config["TESTING"] = testing
    app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
    app.config["UPLOADS"] = {}

    app_root = Path(__file__).parent
    with open(app_root / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    model = None if testing else YOLO(cfg["model"]["weights"])
    conf_threshold = cfg["model"]["confidence_threshold"]
    tmp_dir = app_root / "tmp"
    os.makedirs(tmp_dir, exist_ok=True)

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/upload", methods=["POST"])
    def upload():
        if "video" not in request.files or request.files["video"].filename == "":
            return jsonify({"error": "No file provided"}), 400
        f = request.files["video"]
        suffix = Path(f.filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            return jsonify({"error": "Unsupported file type. Use .mp4, .avi, or .mov"}), 400
        token = str(uuid.uuid4())
        tmp_path = str(tmp_dir / f"{token}{suffix}")
        f.save(tmp_path)
        app.config["UPLOADS"][token] = tmp_path
        return redirect(url_for("stream_page", token=token))

    @app.route("/stream/<token>")
    def stream_page(token):
        return render_template("stream.html", token=token, conf_threshold=conf_threshold)

    @app.route("/stream/<token>/feed")
    def stream_feed(token):
        tmp_path = app.config["UPLOADS"].get(token)
        if not tmp_path or not os.path.exists(tmp_path):
            return "Stream not found", 404

        def generate():
            if model is None:
                return
            try:
                for frame in iter_frames(tmp_path):
                    results = model.predict(frame, conf=conf_threshold, verbose=False)
                    detections = frame_to_detection_dicts(results[0])
                    annotated = draw_detections(frame, detections)
                    _, buf = cv2.imencode(".jpg", annotated)
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" +
                        buf.tobytes() +
                        b"\r\n"
                    )
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                app.config["UPLOADS"].pop(token, None)

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
