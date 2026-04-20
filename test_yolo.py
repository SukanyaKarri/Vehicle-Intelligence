from models.yolo_damage_model import detect_damage_yolo

image_path = r"E:\E drive\Python Practice\Udemy_DA_python\AI-ML-Intersnship-Vehicle Damage Detection Project\damage_type_data\val\glass shatter\51_87.jpg"

detections = detect_damage_yolo(image_path)

print("\nDetections:")
for d in detections:
    print(d)