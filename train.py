import argparse
from ultralytics import YOLO


def train(data: str, epochs: int, batch: int, imgsz: int, name: str, device: str):
    model = YOLO("yolov8n.pt")
    model.train(
        data=data,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        name=name,
        device=device,
        patience=15,
        hsv_h=0.015,
        hsv_s=0.7,
        flipud=0.5,
        mosaic=1.0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n for wildfire/smoke detection.")
    parser.add_argument("--data", default="data/dataset.yaml")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--name", default="pyrosight_v1")
    parser.add_argument("--device", default="", help="cuda device (0,1,2) or '' for auto, 'cpu' to force CPU")
    args = parser.parse_args()
    train(args.data, args.epochs, args.batch, args.imgsz, args.name, args.device)
