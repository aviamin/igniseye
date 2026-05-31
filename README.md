# PyroSight

**Real-time wildfire and smoke detection using YOLOv8n — built for aerial drone footage.**

![Python](https://img.shields.io/badge/python-3.10+-blue?style=flat-square)
![YOLOv8](https://img.shields.io/badge/model-YOLOv8n-orange?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

> Demo GIF will be added after training. See **Results** for sample frames.

---

## How It Works

PyroSight fine-tunes a YOLOv8 Nano model on the D-Fire aerial dataset to detect two classes — `fire` and `smoke` — from video footage. Frames are processed in real time through an OpenCV pipeline. A Flask web interface lets you upload a video and watch annotated playback streamed back as MJPEG.

```
Video file → OpenCV frame loop → YOLOv8n inference
  → draw bounding boxes (red = fire, orange = smoke)
  → stream to browser via Flask MJPEG
```

---

## Results

| Metric | Value |
|--------|-------|
| mAP50 | — |
| Precision | — |
| Recall | — |
| Inference speed (CPU) | — |
| Model size (.pt) | ~6 MB |
| Model size (.tflite INT8) | ~1.5 MB |

*Metrics will be updated after training completes.*

---

## Quick Start

```bash
git clone https://github.com/<your-username>/pyrosight.git
cd pyrosight
pip install -r requirements.txt
```

**Run inference on a video file:**
```bash
python detect.py --video your_clip.mp4 --output results/output.mp4
```

**Run the web demo:**
```bash
python app.py
# open http://localhost:5000
```

---

## Training

```bash
# download D-Fire dataset
git clone https://github.com/gaiasd/DFireDataset.git data/DFire

# train (GPU recommended — use Google Colab if needed)
python train.py --epochs 80 --batch 16

# copy best weights
cp runs/detect/pyrosight_v1/weights/best.pt models/best.pt
```

---

## Export for Drone Deployment (TFLite)

```bash
python export.py --weights models/best.pt --format tflite --int8
```

Produces a TFLite INT8 model (~1.5 MB) optimized for Raspberry Pi 4 inference.

---

## Dataset

- **D-Fire** — Pedro Vinícius A. B. de Venâncio et al. — [github.com/gaiasd/DFireDataset](https://github.com/gaiasd/DFireDataset)  
  21,527 images · 2 classes (fire, smoke) · YOLO format

---

## Future Work

- [ ] Raspberry Pi 4 deployment (on-device TFLite inference via Pi camera)
- [ ] Radio telemetry ground station (send detection events from drone to laptop)
- [ ] GPS coordinate tagging on detections
- [ ] Multi-camera / multi-drone coordination
