#(r"E:\E drive\Python Practice\Udemy_DA_python\AI-ML-Intersnship-Vehicle Damage Detection Project\runs\detect\train-2\weights\best.pt")

from ultralytics import YOLO
import os

# PATH
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "runs",
    "detect",
    "train-2",   
    "weights",
    "best.pt"
)

model = YOLO(r"E:\E drive\Python Practice\Udemy_DA_python\AI-ML-Intersnship-Vehicle Damage Detection Project\runs\detect\train-2\weights\best.pt")

def detect_damage_yolo(image_path, conf=0.35):
    results = model(image_path, conf=conf, verbose=False)[0]

    detections = []

    if results.boxes is None or len(results.boxes) == 0:
        return detections

    img_h, img_w = results.orig_shape
    total_area = img_h * img_w

    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        confidence = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = model.names[cls_id]

        # Area for severity
        area_ratio = ((x2 - x1) * (y2 - y1)) / total_area

        detections.append({
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "confidence": round(confidence, 4),
            "label": label,
            "area_ratio": round(area_ratio, 4)
        })

    # sort by best detection
    detections.sort(key=lambda d: d["confidence"], reverse=True)

    return detections