from ultralytics import YOLO
from pathlib import Path

# Path to your YOLO model
MODEL_PATH = Path(__file__).resolve().parents[2] / "YOLO" / "best (1).pt"

def load_yolo_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")

    return YOLO(str(MODEL_PATH))


def detect_image(model, image):
    results = model.predict(image)
    return results[0].plot()