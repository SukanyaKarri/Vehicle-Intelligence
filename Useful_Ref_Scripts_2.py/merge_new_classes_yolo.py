import os
import shutil

def copy_dataset(src_img_dir, src_lbl_dir, dst_img_dir, dst_lbl_dir, prefix):
    for file in os.listdir(src_img_dir):

        if not file.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        src_img_path = os.path.join(src_img_dir, file)
        src_lbl_path = os.path.join(src_lbl_dir, file.rsplit(".", 1)[0] + ".txt")

        if not os.path.exists(src_lbl_path):
            continue

        # rename to avoid overwrite
        new_name = f"{prefix}_{file}"

        dst_img_path = os.path.join(dst_img_dir, new_name)
        dst_lbl_path = os.path.join(dst_lbl_dir, new_name.rsplit(".", 1)[0] + ".txt")

        shutil.copy(src_img_path, dst_img_path)
        shutil.copy(src_lbl_path, dst_lbl_path)




def merge():

    # ===== PATHS =====
    CARDD = "data/CarDD_release_Dataset/CarDD_release/CarDD_COCO"
    NEW   = "data/final_yolo_dataset"

    MERGED = "data/merged_yolo_dataset"

    import shutil

    shutil.rmtree(MERGED, ignore_errors=True)
    os.makedirs(os.path.join(MERGED, "images/train"), exist_ok=True)
    os.makedirs(os.path.join(MERGED, "images/val"), exist_ok=True)
    os.makedirs(os.path.join(MERGED, "labels/train"), exist_ok=True)
    os.makedirs(os.path.join(MERGED, "labels/val"), exist_ok=True)

    # ===== COPY cardd=====
    copy_dataset(
        os.path.join(CARDD, "train2017"),
        os.path.join(CARDD, "labels/train2017"),
        os.path.join(MERGED, "images/train"),
        os.path.join(MERGED, "labels/train"),
        prefix="cardd"
    )

    copy_dataset(
        os.path.join(CARDD, "val2017"),
        os.path.join(CARDD, "labels/val2017"),
        os.path.join(MERGED, "images/val"),
        os.path.join(MERGED, "labels/val"),
        prefix="cardd"
    )
    # ===== COPY newL =====
    copy_dataset(
        os.path.join(NEW, "images/train"),
        os.path.join(NEW, "labels/train"),
        os.path.join(MERGED, "images/train"),
        os.path.join(MERGED, "labels/train"),
        prefix="new"
    )

    copy_dataset(
        os.path.join(NEW, "images/val"),
        os.path.join(NEW, "labels/val"),
        os.path.join(MERGED, "images/val"),
        os.path.join(MERGED, "labels/val"),
        prefix="new"
    )

    print("✅ Merge completed")


if __name__ == "__main__":
    merge()