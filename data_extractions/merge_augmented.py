import os
import shutil

SRC_IMG = "data/weak_aug_images"
SRC_LBL = "data/weak_aug_labels"

DST_IMG = "data/merged_yolo_dataset/images/train"
DST_LBL = "data/merged_yolo_dataset/labels/train"

for file in os.listdir(SRC_IMG):

    if not file.endswith(".jpg"):
        continue

    img_src = os.path.join(SRC_IMG, file)
    lbl_src = os.path.join(SRC_LBL, file.replace(".jpg", ".txt"))

    new_name = f"aug_{file}"

    shutil.copy(img_src, os.path.join(DST_IMG, new_name))
    shutil.copy(lbl_src, os.path.join(DST_LBL, new_name.replace(".jpg", ".txt")))

print(" Augmented data merged into TRAIN")