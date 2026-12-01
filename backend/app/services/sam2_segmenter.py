
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor

MODEL_ID = "facebook/sam2.1-hiera-tiny"


@lru_cache(maxsize=1)
def load_sam2():
    processor = Sam2Processor.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    model = Sam2Model.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return processor, model, device


def segment_from_points(image_path, points, point_labels=None):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image file not found: {image_path}"
        )

    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    if not points:
        raise ValueError("At least one prompt point is required.")

    if point_labels is None:
        point_labels = [1] * len(points)

    if len(points) != len(point_labels):
        raise ValueError("Point and label counts do not match.")

    clean_points = []

    for point in points:
        if len(point) != 2:
            raise ValueError("Each point must contain x and y coordinates.")

        x = float(point[0])
        y = float(point[1])

        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(
                f"Point ({x}, {y}) is outside the image."
            )

        clean_points.append([x, y])

    clean_labels = [int(label) for label in point_labels]

    if any(label not in (0, 1) for label in clean_labels):
        raise ValueError("Point labels must be 0 or 1.")

    processor, model, device = load_sam2()

    # Shape: batch -> object -> points -> coordinates
    inputs = processor(
        images=image,
        input_points=[[clean_points]],
        input_labels=[[clean_labels]],
        return_tensors="pt"
    )

    inputs = inputs.to(device)

    with torch.inference_mode():
        outputs = model(
            **inputs,
            multimask_output=True
        )

    # Restore masks to the original image dimensions.
    processed_masks = processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"]
    )

    if not processed_masks:
        raise RuntimeError("SAM2 did not return any masks.")

    image_masks = processed_masks[0]

    scores = (
        outputs.iou_scores
        .detach()
        .float()
        .cpu()
        .numpy()
        .reshape(-1)
    )

    if scores.size == 0:
        raise RuntimeError("SAM2 did not return mask quality scores.")

    best_index = int(np.argmax(scores))

    # Handle the object and multimask dimensions safely.
    if image_masks.ndim == 4:
        # [objects, candidate_masks, height, width]
        mask_tensor = image_masks[0, best_index]
    elif image_masks.ndim == 3:
        # [candidate_masks, height, width]
        mask_tensor = image_masks[best_index]
    elif image_masks.ndim == 2:
        mask_tensor = image_masks
    else:
        raise RuntimeError(
            f"Unexpected SAM2 mask dimensions: {image_masks.shape}"
        )

    mask = mask_tensor.detach().cpu().numpy().astype(np.uint8)

    if mask.shape != (height, width):
        raise RuntimeError(
            f"Unexpected mask size {mask.shape}; "
            f"expected {(height, width)}."
        )

    return {
        "mask": mask,
        "score": float(scores[best_index]),
        "width": width,
        "height": height
    }
