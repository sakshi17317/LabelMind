
from backend.app.services.ai_detector import detect_objects

image_path = "test.jpg"

labels = ["person", "car", "dog", "bird", "bicycle"]

print("\nRunning object detection...")

results = detect_objects(image_path, labels, threshold=0.05)

print("\n========== DETECTION RESULTS ==========")
print(f"Total detections: {len(results)}")

if results:
    for index, result in enumerate(results, start=1):
        print(f"\nDetection {index}")
        print(f"Label: {result['label']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Bounding box: {result['bbox']}")
else:
    print("No objects detected. Try another image or different labels.")

print("\n=======================================")
