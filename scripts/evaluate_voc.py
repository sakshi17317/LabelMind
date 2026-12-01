
import argparse
import csv
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

# Add project root to Python path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.ai_detector import detect_objects


VOC_DIR = ROOT / "data" / "datasets" / "VOC2012" / "VOCdevkit" / "VOC2012"

CLASSES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor"
]


def calculate_iou(box1, box2):
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    intersection = max(0, x_right - x_left) * max(
        0, y_bottom - y_top
    )

    area1 = max(0, box1[2] - box1[0]) * max(
        0, box1[3] - box1[1]
    )
    area2 = max(0, box2[2] - box2[0]) * max(
        0, box2[3] - box2[1]
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def read_ground_truth(annotation_dir, image_ids):
    ground_truth = {
        label: defaultdict(list) for label in CLASSES
    }

    for image_id in image_ids:
        xml_path = annotation_dir / f"{image_id}.xml"

        if not xml_path.exists():
            print(f"Warning: Missing annotation {xml_path}")
            continue

        root = ET.parse(xml_path).getroot()

        for obj in root.findall("object"):
            label = obj.findtext("name")

            if label not in CLASSES:
                continue

            difficult = int(obj.findtext("difficult", "0"))

            bbox = obj.find("bndbox")
            if bbox is None:
                continue

            # VOC coordinates are 1-based.
            # Convert to zero-based image coordinates.
            box = [
                float(bbox.findtext("xmin")) - 1,
                float(bbox.findtext("ymin")) - 1,
                float(bbox.findtext("xmax")),
                float(bbox.findtext("ymax"))
            ]

            ground_truth[label][image_id].append({
                "box": box,
                "difficult": difficult,
                "matched": False
            })

    return ground_truth


def get_box_coordinates(detection):
    box = detection["box"]

    x1 = float(box["x"])
    y1 = float(box["y"])
    x2 = x1 + float(box["width"])
    y2 = y1 + float(box["height"])

    return [x1, y1, x2, y2]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Number of validation images to evaluate. 0 means all."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.15,
        help="OWLv2 confidence threshold."
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="IoU threshold for a correct detection."
    )

    args = parser.parse_args()

    annotation_dir = VOC_DIR / "Annotations"
    image_dir = VOC_DIR / "JPEGImages"
    split_file = VOC_DIR / "ImageSets" / "Main" / "val.txt"

    if not split_file.exists():
        raise FileNotFoundError(f"Missing validation file: {split_file}")

    if not annotation_dir.exists() or not image_dir.exists():
        raise FileNotFoundError("VOC Annotations or JPEGImages folder is missing.")

    image_ids = [
        line.strip().split()[0]
        for line in split_file.read_text().splitlines()
        if line.strip()
    ]

    if args.limit > 0:
        image_ids = image_ids[:args.limit]

    print("=" * 60)
    print("LABELMIND - PASCAL VOC 2012 EVALUATION")
    print("=" * 60)
    print(f"Images: {len(image_ids)}")
    print(f"Classes: {len(CLASSES)}")
    print(f"Confidence threshold: {args.threshold}")
    print(f"IoU threshold: {args.iou}")
    print()

    print("Reading ground-truth annotations...")
    ground_truth = read_ground_truth(annotation_dir, image_ids)

    predictions = {
        label: [] for label in CLASSES
    }

    inference_times = []
    successful_images = 0

    print("Loading OWLv2 and running detection...")
    print("The first image may take longer while the model loads.")

    for index, image_id in enumerate(image_ids, start=1):
        image_path = image_dir / f"{image_id}.jpg"

        if not image_path.exists():
            print(f"Warning: Image not found: {image_path}")
            continue

        start = time.perf_counter()

        detections = detect_objects(
            str(image_path),
            CLASSES,
            threshold=args.threshold
        )

        elapsed = time.perf_counter() - start
        inference_times.append(elapsed)
        successful_images += 1

        for detection in detections:
            label = detection["label"]

            if label not in CLASSES:
                continue

            predictions[label].append({
                "image_id": image_id,
                "box": get_box_coordinates(detection),
                "score": float(detection["confidence"])
            })

        if index % 10 == 0 or index == len(image_ids):
            print(
                f"Processed {index}/{len(image_ids)} images | "
                f"Last inference: {elapsed:.2f}s"
            )

    print("\nCalculating evaluation metrics...")

    class_results = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    all_matched_ious = []

    for label in CLASSES:
        class_gt = ground_truth[label]

        # Count only non-difficult ground-truth objects.
        total_gt = sum(
            1
            for objects in class_gt.values()
            for obj in objects
            if obj["difficult"] == 0
        )

        # Reset matching status.
        for objects in class_gt.values():
            for obj in objects:
                obj["matched"] = False

        class_predictions = sorted(
            predictions[label],
            key=lambda item: item["score"],
            reverse=True
        )

        tp = 0
        fp = 0
        matched_ious = []

        for prediction in class_predictions:
            image_id = prediction["image_id"]
            pred_box = prediction["box"]

            objects = class_gt.get(image_id, [])

            if not objects:
                fp += 1
                continue

            overlaps = [
                calculate_iou(pred_box, obj["box"])
                for obj in objects
            ]

            best_index = max(
                range(len(overlaps)),
                key=lambda i: overlaps[i]
            )

            best_iou = overlaps[best_index]
            best_object = objects[best_index]

            if best_iou < args.iou:
                fp += 1
                continue

            if best_object["difficult"] == 1:
                # Ignore detections matching difficult objects.
                continue

            if not best_object["matched"]:
                tp += 1
                best_object["matched"] = True
                matched_ious.append(best_iou)
            else:
                fp += 1

        fn = total_gt - tp

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / total_gt if total_gt else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        mean_iou = (
            sum(matched_ious) / len(matched_ious)
            if matched_ious else 0.0
        )

        class_results.append({
            "class": label,
            "ground_truth": total_gt,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "mean_matched_iou": mean_iou
        })

        total_tp += tp
        total_fp += fp
        total_fn += fn
        all_matched_ious.extend(matched_ious)

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    mean_iou = (
        sum(all_matched_ious) / len(all_matched_ious)
        if all_matched_ious else 0.0
    )

    average_time = (
        sum(inference_times) / len(inference_times)
        if inference_times else 0.0
    )

    output_dir = ROOT / "evaluation" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    class_csv = output_dir / "voc2012_owlv2_class_metrics.csv"

    with class_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(class_results[0].keys())
        )
        writer.writeheader()
        writer.writerows(class_results)

    summary_csv = output_dir / "voc2012_owlv2_summary.csv"

    summary = {
        "images_requested": len(image_ids),
        "images_evaluated": successful_images,
        "confidence_threshold": args.threshold,
        "iou_threshold": args.iou,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "mean_matched_iou": mean_iou,
        "average_inference_time_seconds": average_time,
        "total_inference_time_seconds": sum(inference_times)
    }

    with summary_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(summary.keys())
        )
        writer.writeheader()
        writer.writerow(summary)

    print("\n" + "=" * 60)
    print("OVERALL EVALUATION RESULTS")
    print("=" * 60)

    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nResults saved:")
    print(class_csv)
    print(summary_csv)
    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
