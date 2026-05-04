import os
import shutil
import yaml
import hashlib


# ===== LOAD CLASS NAMES =====
def load_class_names(yaml_path):
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    return data['names']


# ===== FINAL CLASS LIST =====
FINAL_CLASSES = [
    "dent",
    "scratch",
    "crack",
    "glass shatter",
    "lamp broken",
    "tire flat",
    "bumper damage",
    "side mirror",
    "smash"
]


# ===== CLASS MAP =====
CLASS_MAP = {
    'runningboard-dent': "dent",
    'bonnet-dent': "dent",
    "fender-dent": "dent",
    "pillar-dent": "dent",
    'quaterpanel-dent': "dent",
    'roof-dent': "dent",
    "minor-deformation": "dent",
    "medium-bodypanel-dent": "dent",
    "door dent": "dent",
    "doorouter-dent": "dent",
    "dent": "dent",

    "scratch": "scratch",
    "scratch1": "scratch",
    "scratch2": "scratch",
    "scratch3": "scratch",
    "paint_scratch": "scratch",
    "doorouter-scratch": "scratch",
    "paint-trace": "scratch",
    "front-bumper-scratch": "scratch",
    "rear-bumper-scratch": "scratch",
    "paint-chips":"scratch",
    "paint-chip":"scratch",

    "crack": "crack",
    "car-part-crack": "crack",
    "chipped": "crack",

    "glass shatter": "glass shatter",
    "glass-crack": "glass shatter",
    "glass-break": "glass shatter",
    "front-windscreen-damage": "glass shatter",
    "rear-windscreen-damage": "glass shatter",

    "lamp broken": "lamp broken",
    "lamp-crack": "lamp broken",
    "head lamp broken": "lamp broken",
    "headlight": "lamp broken",
    "taillight-damage": "lamp broken",
    "headlight-damage": "lamp broken",
    "signlight-damage": "lamp broken",
    "tail lamp broken": "lamp broken",

    "tire flat": "tire flat",
    "flat-tire": "tire flat",

    # NEW
    "front bumper and reinforcement": "bumper damage",
    "front bumper and reinforcement-left side": "bumper damage",
    "front bumper and reinforcement-right side": "bumper damage",
    "bumper dent": "bumper damage",
    "front-bumper-dent": "bumper damage",
    "rear-bumper-dent": "bumper damage",

    "major-rear-bumper-dent": "smash",
    "moderate-deformation": "smash",
    "severe-deformation": "smash",
    "accident": "smash",
    "full damage": "smash",
    "smash":"smash",

    "sidemirror-damage": "side mirror",
    "side mirror damage": "side mirror",
    "side-mirror-crack" : "side mirror"
}


OUTPUT_DATASET = "data/final_yolo_dataset"


# ===== CORE FUNCTION =====
def process_dataset_split(dataset_path, split):

    yaml_path = os.path.join(dataset_path, "data.yaml")
    class_names = load_class_names(yaml_path)

    image_dir = os.path.join(dataset_path, split, "images")
    label_dir = os.path.join(dataset_path, split, "labels")

    if not os.path.exists(label_dir):
        print(f"⚠ Skipping {dataset_path} ({split}) — no labels folder")
        return

    for file in os.listdir(label_dir):

        if not file.endswith(".txt"):
            continue

        label_path = os.path.join(label_dir, file)

        image_path = os.path.join(image_dir, file.replace(".txt", ".jpg"))
        if not os.path.exists(image_path):
            image_path = os.path.join(image_dir, file.replace(".txt", ".png"))

        if not os.path.exists(image_path):
            continue

        with open(label_path, "r") as f:
            lines = f.readlines()

        new_lines = []

        for line in lines:
            parts = list(map(float, line.strip().split()))
            if len(parts) < 5:
                continue

            class_id = int(parts[0])
            coords = parts[1:]

            # polygon → bbox
            if len(coords) > 4:
                xs = coords[0::2]
                ys = coords[1::2]

                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)

                x = (x_min + x_max) / 2
                y = (y_min + y_max) / 2
                w = x_max - x_min
                h = y_max - y_min
            else:
                x, y, w, h = coords

            class_name = class_names[class_id].strip().lower()

            if class_name not in CLASS_MAP:
                print("Skipped class:", class_name)
                continue

            new_class = CLASS_MAP[class_name]
            new_class_id = FINAL_CLASSES.index(new_class)

            if w <= 0 or h <= 0:
                continue

            new_lines.append(f"{new_class_id} {x} {y} {w} {h}\n")

        if len(new_lines) == 0:
            continue

        # ===== SAVE =====
        dataset_name = os.path.basename(dataset_path).replace(" ", "_").replace(".", "_")

        base = os.path.splitext(os.path.basename(image_path))[0]
        hash_suffix = hashlib.md5(base.encode()).hexdigest()[:6]

        save_name = f"{dataset_name}_{base[:40]}_{hash_suffix}"

        save_img = os.path.join(
            OUTPUT_DATASET,
            f"images/{split}",
            f"{save_name}.jpg"
        )

        save_lbl = os.path.join(
            OUTPUT_DATASET,
            f"labels/{split}",
            f"{save_name}.txt"
        )

        os.makedirs(os.path.dirname(save_img), exist_ok=True)
        os.makedirs(os.path.dirname(save_lbl), exist_ok=True)

        if os.path.exists(save_img):
            print("Duplicate skipped:", save_img)
            continue

        shutil.copy(image_path, save_img)

        with open(save_lbl, "w") as f:
            f.writelines(new_lines)


# ===== MAIN =====
if __name__ == "__main__":

    DATASETS = [
        "data/raw_datasets/Annotating vipposhan robo",
        "data/raw_datasets/Car Damge Seveirty Detection carDDv1l",
        "data/raw_datasets/Car Defect v4.v1",
        "data/raw_datasets/car-damage.v1i.yolov8"
    ]

    for ds in DATASETS:
        print(f"\nProcessing: {ds}")

        process_dataset_split(ds, "train")
        process_dataset_split(ds, "val")
        process_dataset_split(ds, "valid")
        process_dataset_split(ds, "test")

    print("\nDONE — Dataset ready at data/final_yolo_dataset/")