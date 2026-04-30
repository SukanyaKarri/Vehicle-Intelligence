import os
import cv2
from ultralytics import YOLO

#  Use YOUR trained YOLO model
YOLO_MODEL_PATH = "runs/detect/train-2/weights/best.pt"

#  Kaggle dataset path
DATASET_DIR = "data/kaggle_severity/train"

# Debug settings
SAVE_DEBUG = True
DEBUG_DIR = "outputs/kaggle_yolo_debug"
os.makedirs(DEBUG_DIR, exist_ok=True)

# Load YOLO model
model = YOLO(YOLO_MODEL_PATH)


def process_folder(folder_path, label):
    for img_name in os.listdir(folder_path):

        img_path = os.path.join(folder_path, img_name)

        if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        image = cv2.imread(img_path)

        if image is None:
            print(f" Failed to load: {img_path}")
            continue

        #  Create debug copy (VERY IMPORTANT)
        debug_img = image.copy()

        # Run YOLO
        results = model(image)

        print(f"\n📸 {label} → {img_name}")

        found = False

        for r in results:
            if r.boxes is None:
                continue

            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]

                # Confidence filter to avoid noise
                if conf < 0.24:
                    continue

                found = True

                print(f"  {cls_name} | bbox: {(x1,y1,x2,y2)} | conf: {conf:.2f}")

                if SAVE_DEBUG:
                    # Draw bounding box
                    cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Label text
                    cv2.putText(
                        debug_img,
                        f"{cls_name} {conf:.2f}",
                        (x1, max(y1 - 5, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1
                    )

        #  Save ONCE per image
        if SAVE_DEBUG:
            save_path = os.path.join(DEBUG_DIR, f"{label}_{img_name}")
            cv2.imwrite(save_path, debug_img)

        if not found:
            print("   No detections")


def run():
    for label in ["minor", "moderate", "severe"]:
        folder = os.path.join(DATASET_DIR, label)

        if not os.path.exists(folder):
            print(f" Missing folder: {folder}")
            continue

        print("\n==============================")
        print(f"Processing: {label}")
        print("==============================")

        process_folder(folder, label)


if __name__ == "__main__":
    run()