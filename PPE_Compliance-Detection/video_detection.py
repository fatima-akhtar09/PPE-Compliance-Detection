
from pathlib import Path
import cv2

def detect_video(model, input_path, output_folder, conf=0.4, imgsz=640):

    output_folder = Path(output_folder).resolve()
    output_folder.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=str(input_path),
        conf=conf,
        imgsz=imgsz,
        save=True,
        stream=True,
        project=str(output_folder),
        name="detected_video",
        exist_ok=True,
        line_width=2
    )

    for result in results:
        pass

    saved_folder = output_folder / "detected_video"

    videos = [
        file for file in saved_folder.iterdir()
        if file.suffix.lower() in [".avi", ".mp4", ".mov"]
    ]

    if not videos:
        raise FileNotFoundError("YOLO output video not found.")

    detected_video = max(videos, key=lambda file: file.stat().st_mtime)

    cap = cv2.VideoCapture(str(detected_video))

    if not cap.isOpened():
        raise RuntimeError("Could not open YOLO output video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    mp4_path = output_folder / "detected_output.mp4"

    writer = cv2.VideoWriter(
        str(mp4_path),
        cv2.VideoWriter_fourcc(*"avc1"),
        fps if fps > 0 else 25,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("MP4 encoder could not be opened. Conversion needs a different codec.")

    while True:
        success, frame = cap.read()

        if not success:
            break

        writer.write(frame)

    cap.release()
    writer.release()

    if not mp4_path.exists() or mp4_path.stat().st_size == 0:
        raise RuntimeError("MP4 conversion failed.")

    return mp4_path

