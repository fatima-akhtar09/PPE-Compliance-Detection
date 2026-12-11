import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from PIL import Image, ImageDraw

MODEL_ID = "IDEA-Research/grounding-dino-tiny"


def load_grounding_dino():
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID)

    return processor, model


def detect_grounding_dino(processor, model, image):

    labels = [
        "helmet",
        "safety vest",
        "gloves",
        "safety boots",
        "safety goggles",
        "person"
    ]

    inputs = processor(
        images=image,
        text=[labels],
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=0.25,
        text_threshold=0.25,
        target_sizes=[(image.height, image.width)]
    )[0]

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    for box, score, label in zip(
        results["boxes"],
        results["scores"],
        results["labels"]
    ):
        x1, y1, x2, y2 = box.tolist()

        draw.rectangle(
            (x1, y1, x2, y2),
            outline="red",
            width=3
        )

        draw.text(
            (x1, y1),
            f"{label}: {score:.2f}",
            fill="red"
        )

    return annotated
