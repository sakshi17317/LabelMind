
from collections import defaultdict


def annotation_box(annotation):
    """Convert a bounding box or polygon into [x1, y1, x2, y2]."""
    coordinates = annotation.get("coordinates") or {}

    if annotation.get("annotation_type") == "bbox":
        x = float(coordinates.get("x", 0))
        y = float(coordinates.get("y", 0))
        width = float(coordinates.get("width", 0))
        height = float(coordinates.get("height", 0))

        return [x, y, x + width, y + height]

    points = coordinates.get("points", [])

    if not points:
        return [0, 0, 0, 0]

    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]

    return [min(xs), min(ys), max(xs), max(ys)]


def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def calculate_ap(recall_values, precision_values):
    """Calculate AP using 101-point interpolated precision."""
    if not recall_values:
        return 0.0

    interpolated = []

    for recall_level in [i / 100 for i in range(101)]:
        eligible = [
            precision
            for recall, precision in zip(
                recall_values, precision_values
            )
            if recall >= recall_level
        ]

        interpolated.append(max(eligible, default=0.0))

    return sum(interpolated) / len(interpolated)


def evaluate_class(
    ground_truth_by_image,
    predictions,
    iou_threshold
):
    total_ground_truth = sum(
        len(items) for items in ground_truth_by_image.values()
    )

    if total_ground_truth == 0:
        return {
            "TP": 0,
            "FP": 0,
            "FN": 0,
            "precision": None,
            "recall": None,
            "F1": None,
            "AP": None,
            "ground_truth_count": 0,
            "prediction_count": len(predictions)
        }

    matched = {
        image_id: set()
        for image_id in ground_truth_by_image
    }

    ordered_predictions = sorted(
        predictions,
        key=lambda item: item["confidence"],
        reverse=True
    )

    true_positives = []
    false_positives = []

    for prediction in ordered_predictions:
        image_id = prediction["image_id"]
        candidates = ground_truth_by_image.get(image_id, [])

        best_iou = 0.0
        best_index = -1

        for index, ground_truth in enumerate(candidates):
            if index in matched.get(image_id, set()):
                continue

            overlap = calculate_iou(
                prediction["box"],
                ground_truth
            )

            if overlap > best_iou:
                best_iou = overlap
                best_index = index

        if best_iou >= iou_threshold and best_index >= 0:
            matched.setdefault(image_id, set()).add(best_index)
            true_positives.append(1)
            false_positives.append(0)
        else:
            true_positives.append(0)
            false_positives.append(1)

    tp = sum(true_positives)
    fp = sum(false_positives)
    fn = total_ground_truth - tp

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / total_ground_truth if total_ground_truth else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    cumulative_tp = 0
    cumulative_fp = 0
    recall_values = []
    precision_values = []

    for current_tp, current_fp in zip(
        true_positives, false_positives
    ):
        cumulative_tp += current_tp
        cumulative_fp += current_fp

        recall_values.append(cumulative_tp / total_ground_truth)
        precision_values.append(
            cumulative_tp / (cumulative_tp + cumulative_fp)
        )

    ap = calculate_ap(recall_values, precision_values)

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "F1": round(f1, 4),
        "AP": round(ap, 4),
        "ground_truth_count": total_ground_truth,
        "prediction_count": len(predictions)
    }


def evaluate_project(images, labels, annotations_by_image):
    """
    Evaluate AI/SAM2 predictions against independently marked
    ground-truth annotations.

    annotations_by_image:
        {image_id: [annotation_dict, ...]}
    """

    thresholds = [
        round(0.50 + step * 0.05, 2)
        for step in range(10)
    ]

    all_results = {}
    all_class_aps = {threshold: [] for threshold in thresholds}

    total_tp = 0
    total_fp = 0
    total_fn = 0
    evaluated_classes = 0

    for label in labels:
        label_id = label["id"]
        label_name = label["name"]

        ground_truth_by_image = defaultdict(list)
        predictions = []

        for image in images:
            image_id = image["id"]

            for annotation in annotations_by_image.get(image_id, []):
                if annotation.get("label_id") != label_id:
                    continue

                source = annotation.get("source")
                status = annotation.get("status")

                if status == "rejected":
                    continue

                if source == "ground_truth":
                    ground_truth_by_image[image_id].append(
                        annotation_box(annotation)
                    )

                elif source in ("ai", "sam2"):
                    predictions.append({
                        "image_id": image_id,
                        "box": annotation_box(annotation),
                        "confidence": float(
                            annotation.get("confidence") or 0
                        )
                    })

        results_by_threshold = {}

        for threshold in thresholds:
            result = evaluate_class(
                ground_truth_by_image,
                predictions,
                threshold
            )

            results_by_threshold[str(threshold)] = result

            if result["AP"] is not None:
                all_class_aps[threshold].append(result["AP"])

        result_50 = results_by_threshold["0.5"]

        has_ground_truth = result_50["ground_truth_count"] > 0

        if has_ground_truth:
            evaluated_classes += 1
            total_tp += result_50["TP"]
            total_fp += result_50["FP"]
            total_fn += result_50["FN"]

        ap_values = [
            results_by_threshold[str(threshold)]["AP"]
            for threshold in thresholds
            if results_by_threshold[str(threshold)]["AP"] is not None
        ]

        class_map = (
            sum(ap_values) / len(ap_values)
            if ap_values else None
        )

        all_results[label_name] = {
            "ground_truth_count": result_50["ground_truth_count"],
            "prediction_count": result_50["prediction_count"],
            "TP": result_50["TP"],
            "FP": result_50["FP"],
            "FN": result_50["FN"],
            "precision": result_50["precision"],
            "recall": result_50["recall"],
            "F1": result_50["F1"],
            "AP50": result_50["AP"],
            "AP50_95": (
                round(class_map, 4)
                if class_map is not None else None
            )
        }

    if evaluated_classes == 0:
        return {
            "status": "not_evaluated",
            "message": (
                "No ground-truth annotations found. "
                "Mark independently verified annotations as "
                "ground truth before evaluating."
            ),
            "iou_threshold": 0.5,
            "evaluated_classes": 0,
            "totals": None,
            "mAP50": None,
            "mAP50_95": None,
            "per_label": all_results
        }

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

    map50 = (
        sum(all_class_aps[0.5]) / len(all_class_aps[0.5])
        if all_class_aps[0.5] else None
    )

    map50_95_values = [
        sum(values) / len(values)
        for values in all_class_aps.values()
        if values
    ]

    map50_95 = (
        sum(map50_95_values) / len(map50_95_values)
        if map50_95_values else None
    )

    return {
        "status": "evaluated",
        "iou_threshold": 0.5,
        "map50": round(map50, 4) if map50 is not None else None,
        "map50_95": (
            round(map50_95, 4)
            if map50_95 is not None else None
        ),
        "evaluated_classes": evaluated_classes,
        "iou_thresholds": thresholds,
        "totals": {
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "F1": round(f1, 4)
        },
        "per_label": all_results,
        "note": (
            "Bounding-box IoU evaluation. Polygon annotations are "
            "evaluated using their bounding extents, not pixel masks. "
            "AP uses 101-point interpolated precision."
        )
    }
