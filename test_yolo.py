from models.yolo_damage_model import detect_damage_yolo

image_path = r"C:\Users\ABC\OneDrive\Pictures\My\Vehicle Detection Sample Damge Files\Testing\Severe\Multi-d1.webp"

detections = detect_damage_yolo(image_path)

print("\nDetections:")
for d in detections:
    print(d)