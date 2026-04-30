from fastapi import APIRouter, UploadFile, File
import cv2

from models.yolo_damage_model import detect_damage_yolo
from models.damage_model_type import predict_damage_type
from models.severity_model import predict_severity

router = APIRouter()

@router.post("/analyze_experiment")
def analyze_experiment(image: UploadFile = File(...)):

    file_path = f"temp_{image.filename}"

    with open(file_path, "wb") as f:
        f.write(image.file.read())

    image_cv = cv2.imread(file_path)

    detections = detect_damage_yolo(file_path)

    results = []

    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        crop = image_cv[y1:y2, x1:x2]

        label, label_conf = predict_damage_type(crop)
        severity, sev_conf = predict_severity(crop)

        results.append({
            "yolo_label": det["label"],
            "cnn_label": label,
            "severity": severity
        })

    return {"results": results}