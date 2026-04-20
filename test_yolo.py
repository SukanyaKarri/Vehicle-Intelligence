from models.yolo_damage_model import detect_damage_yolo

image_path = r"C:\Users\ABC\OneDrive\Pictures\My\Vehicle Detection Sample Damge Files\Multiple-d.jpg"

detections = detect_damage_yolo(image_path)

print("\nDetections:")
for d in detections:
    print(d)