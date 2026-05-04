import os
import shutil

LABELS_DIR = "data/merged_yolo_dataset/labels/train"
IMAGES_DIR = "data/merged_yolo_dataset/images/train"

OUT_LABELS = "data/weak_class_labels"
OUT_IMAGES = "data/weak_class_images"

os.makedirs(OUT_LABELS, exist_ok=True)
os.makedirs(OUT_IMAGES, exist_ok=True)

WEAK_CLASSES = {"2", "5", "7"}  # glass, tire, smash

for file in os.listdir(LABELS_DIR):
    if not file.endswith(".txt"):
        continue

    path = os.path.join(LABELS_DIR, file)

    with open(path, "r") as f:
        lines = f.readlines()

    for line in lines:
        cls = line.split()[0]
        if cls in WEAK_CLASSES:
            # copy label
            shutil.copy(path, os.path.join(OUT_LABELS, file))

            # copy image
            img_file = file.replace(".txt", ".jpg")
            img_path = os.path.join(IMAGES_DIR, img_file)

            if os.path.exists(img_path):
                shutil.copy(img_path, os.path.join(OUT_IMAGES, img_file))
            break