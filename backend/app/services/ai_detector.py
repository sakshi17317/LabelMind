
from functools import lru_cache

import torch
from PIL import Image
from transformers import Owlv2Processor, Owlv2ForObjectDetection

MODEL_ID = "google/owlv2-base-patch16-ensemble"


@lru_cache(maxsize=1)
def load_detector():
    processor = Owlv2Processor.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    model = Owlv2ForObjectDetection.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return processor, model, device


def detect_objects(image_path, labels, threshold=0.15):
    if not labels:
        return []

    image = Image.open(image_path).convert("RGB")
    processor, model, device = load_detector()

    # OWLv2 expects a batch of text-query lists.
    text_queries = [[
        f"a photo of a {str(label).strip()}"
        for label in labels
        if str(label).strip()
    ]]

    if not text_queries[0]:
        return []

    inputs = processor(
        text=text_queries,
        images=image,
        return_tensors="pt"
    )

    inputs = inputs.to(device)

    with torch.inference_mode():
        outputs = model(**inputs)

    target_sizes = torch.tensor([
        (image.height, image.width)
    ])

    # Transformers 5.x uses grounded object detection post-processing.
    results = processor.post_process_grounded_object_detection(
        outputs=outputs,
        target_sizes=target_sizes,
        threshold=float(threshold),
        text_labels=text_queries
    )[0]

    detections = []

    for score, label_index, box in zip(
        results["scores"],
        results["labels"],
        results["boxes"]
    ):
        index = int(label_index.item())

        if index < 0 or index >= len(text_queries[0]):
            continue

        x1, y1, x2, y2 = [
            float(value)
            for value in box.detach().cpu().tolist()
        ]

        detections.append({
            "label": str(labels[index]),
            "box": {
                "x": max(0.0, x1),
                "y": max(0.0, y1),
                "width": max(0.0, min(float(image.width), x2) - max(0.0, x1)),
                "height": max(0.0, min(float(image.height), y2) - max(0.0, y1))
            },
            "confidence": float(score.detach().cpu().item())
        })

    return detections
