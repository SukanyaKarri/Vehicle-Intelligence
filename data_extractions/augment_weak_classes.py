import os
import cv2
import albumentations as A

IMG_DIR = "data/weak_class_images"
LBL_DIR = "data/weak_class_labels"

OUT_IMG = "data/weak_aug_images"
OUT_LBL = "data/weak_aug_labels"

os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_LBL, exist_ok=True)

transform = A.Compose(
    [
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.Rotate(limit=10, p=0.5),
        A.GaussNoise(p=0.3),
        A.Blur(p=0.3)
    ],
    bbox_params=A.BboxParams(
        format='yolo',
        label_fields=['class_labels'],
        min_visibility=0.3,     # 🔥 drop boxes mostly out of frame
        clip=True               # 🔥 FIX: clips negative values to 0–1
    )
)

count = 0

for file in os.listdir(IMG_DIR):

    # FIX 1: support all formats
    if not file.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img_path = os.path.join(IMG_DIR, file)

    # FIX 2: robust label name
    base_name = file.rsplit(".", 1)[0]
    lbl_path = os.path.join(LBL_DIR, base_name + ".txt")

    if not os.path.exists(lbl_path):
        print(" Missing label:", file)
        continue

    image = cv2.imread(img_path)

    if image is None:
        print(" Image read failed:", file)
        continue

    bboxes = []
    class_labels = []

    with open(lbl_path, "r") as f:
        for line in f.readlines():
            parts = line.strip().split()
            class_labels.append(int(parts[0]))
            bboxes.append([float(x) for x in parts[1:]])

    # apply augmentation 2 times per image
    for i in range(2):

        augmented = transform(image=image, bboxes=bboxes, class_labels=class_labels)

        aug_boxes = augmented["bboxes"]
        aug_labels = augmented["class_labels"]

        # FIX 3: skip invalid bbox outputs
        if len(aug_boxes) == 0:
            continue

        new_name = f"{base_name}_aug{i}.jpg"

        cv2.imwrite(os.path.join(OUT_IMG, new_name), augmented["image"])

        with open(os.path.join(OUT_LBL, new_name.replace(".jpg", ".txt")), "w") as f:
            for cls, box in zip(aug_labels, aug_boxes):
                f.write(f"{cls} {' '.join(map(str, box))}\n")

        count += 1

print(" Total augmented images:", count)