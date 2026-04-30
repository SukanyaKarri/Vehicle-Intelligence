import os

# ===== CONFIG =====
LABEL_DIRS = [
    "data/merged_yolo_dataset/labels/train",
    "data/merged_yolo_dataset/labels/val"
]

IMAGE_DIRS = [
    "data/merged_yolo_dataset/images/train",
    "data/merged_yolo_dataset/images/val"
]

REMOVE_CLASSES = {8, 9}  # windshield crack, mirror damage


def process_folder(label_dir, image_dir):
    removed_labels = 0
    removed_images = 0

    for file in os.listdir(label_dir):
        if not file.endswith(".txt"):
            continue

        label_path = os.path.join(label_dir, file)

        with open(label_path, "r") as f:
            lines = f.readlines()

        new_lines = []
        for line in lines:
            class_id = int(line.split()[0])
            if class_id not in REMOVE_CLASSES:
                new_lines.append(line)

        if len(new_lines) == 0:
            # delete label + image
            os.remove(label_path)
            removed_labels += 1

            img_name = file.replace(".txt", ".jpg")
            img_path = os.path.join(image_dir, img_name)

            if os.path.exists(img_path):
                os.remove(img_path)
                removed_images += 1

        else:
            with open(label_path, "w") as f:
                f.writelines(new_lines)

    print(f"\n📂 {label_dir}")
    print(f"Removed empty labels: {removed_labels}")
    print(f"Removed images: {removed_images}")


def main():
    for l_dir, i_dir in zip(LABEL_DIRS, IMAGE_DIRS):
        process_folder(l_dir, i_dir)


if __name__ == "__main__":
    main()