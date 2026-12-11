print("OWL MODEL FILE LOADED")
import time
import torch
from transformers import pipeline
from PIL import Image, ImageDraw


def load_owl_model():

    print("OWLv2: Starting model loading...")
    start = time.time()

    model = pipeline(
        task="zero-shot-object-detection",
        model="google/owlv2-base-patch16-ensemble",
        device=-1
    )

    print(f"OWLv2: Model loaded in {time.time() - start:.2f} seconds")

    return model



def detect_owl_image(model, image):

    labels = [
        "helmet",
        "safety vest",
        "gloves",
        "safety boots",
        "safety goggles",
        "person"
    ]

    print("OWLv2: Starting image detection...")
    print("OWLv2: Image size:", image.size)
    print("OWLv2: Number of labels:", len(labels))
    print("OWLv2: Sending image to model...")

    import time
    start = time.time()

    predictions = model(
        image,
        candidate_labels=labels,
        threshold=0.15
    )

    print("OWLv2: Model returned predictions!")
    print(f"OWLv2: Detection completed in {time.time() - start:.2f} seconds")
    print("OWLv2: Number of detections:", len(predictions))

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    for pred in predictions:

        box = pred["box"]

        draw.rectangle(
            (
                box["xmin"],
                box["ymin"],
                box["xmax"],
                box["ymax"]
            ),
            outline="red",
            width=3
        )

        label = f'{pred["label"]}: {pred["score"]:.2f}'

        draw.text(
            (box["xmin"], box["ymin"]),
            label,
            fill="red"
        )

    print("OWLv2: Returning annotated image.")

    return annotated
