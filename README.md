# PyroSight

**Real-time wildfire and smoke detection using YOLOv8n — built for aerial drone footage.**

![Python](https://img.shields.io/badge/python-3.10+-blue?style=flat-square)
![YOLOv8](https://img.shields.io/badge/model-YOLOv8n-orange?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

---

![Demo](assets/demo.gif)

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

Trained on the D-Fire dataset (17,195 images, 60 epochs, T4 GPU). Evaluated on held-out test set (4,306 images).

| Metric | All classes | Smoke | Fire |
|--------|-------------|-------|------|
| mAP50 | **0.753** | 0.816 | 0.690 |
| mAP50-95 | **0.428** | 0.496 | 0.361 |
| Precision | **0.761** | 0.803 | 0.719 |
| Recall | **0.684** | 0.763 | 0.605 |
| Model size (.pt) | 6.2 MB | — | — |

### Training Curves

![Training results](assets/results.png)

### Full Training Dashboard

![Training dashboard](assets/training_dashboard.png)

### Confusion Matrix

![Confusion matrix](assets/confusion_matrix.png)

### Precision–Recall Curve

![PR curve](assets/pr_curve.png)

### Sample Detections (validation set)

![Validation predictions](assets/val_predictions.jpg)

---

## Quick Start

```bash
git clone https://github.com/aviamin/pyrosight.git
cd pyrosight
pip install -r requirements.txt
```

> Model weights are not included in the repo. Download `best.pt` from the [Kaggle notebook output](https://www.kaggle.com/code/aviamin/fire-smoke-detection) and place it at `models/best.pt`.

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

# train (GPU recommended — use Kaggle or Google Colab)
python train.py --epochs 80 --batch 16

# copy best weights
cp runs/detect/pyrosight_v1/weights/best.pt models/best.pt
```

Full training notebook: [kaggle.com/code/aviamin/fire-smoke-detection](https://www.kaggle.com/code/aviamin/fire-smoke-detection)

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
