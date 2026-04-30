import os
import shutil
import yaml


# ===== LOAD CLASS NAMES =====
def load_class_names(yaml_path):
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    return data['names']


# ===== FINAL CLASS LIST =====
FINAL_CLASSES = [
    "crack",
    "dent",
    "glass shatter",
    "lamp broken",
    "scratch",
    "tire flat",
    "bumper damage",
    "smash",
    
]


CLASS_MAP = {

    # ===== EXISTING =====
    "dent": "dent",
    "Dent":"dent",
    "door dent":"dent",

    "scratches": "scratch",
    "paint_scratch": "scratch",
    "paint-chips": "scratch",
    "scratch" : "scratch",

    "crack": "crack",
    "car-part-crack": "crack",
    "chipped": "crack",

    "glass shatter":"glass shatter",
    "glass-crack": "glass shatter",
    "windshield" : "glass shatter",
    "glass-break" : "glass shatter",


    "lamp broken":"lamp broken",
    "lamp-crack": "lamp broken",
    "head lamp broken": "lamp broken",
    "headlight": "lamp broken",
    "tail lamp broken": "lamp broken",
    "broken":"lamp broken",
    "light":"lamp broken",

    "tire flat":"tire flat",
    "flat-tire": "tire flat",
    

    # ===== NEW =====
    "bumper damage":"bumper damage",
    "front bumper and reinforcement": "bumper damage",
    "front bumper and reinforcement-left side": "bumper damage",
    "front bumper and reinforcement-right side": "bumper damage",
    "bumper"      : "bumper damage",
    "bumper dent": "bumper damage",

    "smash":"smash",
    "moderate-deformation": "smash",
    "severe-deformation": "smash",
    "detachment": "smash",
    "accident": "smash",
    "damage":"smash"

    
}


# ===== PATHS =====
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

            coords = parts[1:]

            # If polygon (more than 4 values)
            if len(coords) > 4:
                xs = coords[0::2]
                ys = coords[1::2]

                x_min = min(xs)
                x_max = max(xs)
                y_min = min(ys)
                y_max = max(ys)

                x = (x_min + x_max) / 2
                y = (y_min + y_max) / 2
                w = x_max - x_min
                h = y_max - y_min

            # Normal bbox
            else:
                x, y, w, h = coords
            
            # Always split into groups of 4
            class_name = class_names[class_id].lower()

            if class_name not in CLASS_MAP:
                print("Skipped class:", class_name)
                continue
            

            new_class = CLASS_MAP[class_name]
            new_class_id = FINAL_CLASSES.index(new_class)

            # polygon → bbox
            if len(coords) > 4:
                xs = coords[0::2]
                ys = coords[1::2]

                x_min = min(xs)
                x_max = max(xs)
                y_min = min(ys)
                y_max = max(ys)

                x = (x_min + x_max) / 2
                y = (y_min + y_max) / 2
                w = x_max - x_min
                h = y_max - y_min
            else:
                x, y, w, h = coords

            # validation
            if w <= 0 or h <= 0:
                continue
            if x <= 0 or y <= 0:
                continue

            # ✅ ONLY ONE LINE PER OBJECT
            new_lines.append(f"{new_class_id} {x} {y} {w} {h}\n")
                                
        if len(new_lines) == 0:
            continue

        save_img = os.path.join(OUTPUT_DATASET, f"images/{split}", os.path.basename(image_path))
        save_lbl = os.path.join(OUTPUT_DATASET, f"labels/{split}", os.path.basename(label_path))

        os.makedirs(os.path.dirname(save_img), exist_ok=True)
        os.makedirs(os.path.dirname(save_lbl), exist_ok=True)

        shutil.copy(image_path, save_img)

        with open(save_lbl, "w") as f:
            f.writelines(new_lines)


# ===== MAIN =====
if __name__ == "__main__":

    DATASETS = [
        "data/raw_datasets/Annotating vipposhan robo",
        "data/raw_datasets/Car Damge Seveirty Detection carDDv1l",
        "data/raw_datasets/Car Defect v4.v1",
        "data/raw_datasets/Car Damage Detection"
    ]

    for ds in DATASETS:
        print(f"\nProcessing: {ds}")

        process_dataset_split(ds, "train")

        # try both val / valid automatically
        process_dataset_split(ds, "val")
        process_dataset_split(ds, "valid")
        process_dataset_split(ds, "test")

    print("\n DONE — Dataset ready at data/final_yolo_dataset/")