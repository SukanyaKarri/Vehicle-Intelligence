import os
import shutil

BASE = "data/CarDD_release_Dataset/CarDD_release/CarDD_COCO"

for split in ["train2017", "val2017"]:
    img_dir = os.path.join(BASE, split)
    label_dir = os.path.join(BASE, "labels", split)

    print(f"\nMerging {split}...")

    for file in os.listdir(label_dir):
        src = os.path.join(label_dir, file)
        dst = os.path.join(img_dir, file)

        shutil.copy(src, dst)

    print(f" Done {split}")