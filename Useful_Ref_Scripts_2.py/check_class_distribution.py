import os
from collections import defaultdict

LABEL_DIRS = [
    #"data/final_yolo_dataset/labels/train",
    #"data/final_yolo_dataset/labels/val"
    #"data/merged_yolo_dataset/labels/train",
    #"data/merged_yolo_dataset/labels/val",
    "data/final_yolo_dataset/labels/train",
    "data/final_yolo_dataset/labels/val"

]

CLASS_NAMES = [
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


def count_classes(label_dir):
    counts = defaultdict(int)

    for file in os.listdir(label_dir):
        if file.endswith(".txt"):
            with open(os.path.join(label_dir, file)) as f:
                for line in f:
                    cls = int(float(line.split()[0]))
                    counts[cls] += 1

    return counts


for split_dir in LABEL_DIRS:
    print(f"\n {split_dir}")
    counts = count_classes(split_dir)

    total = sum(counts.values())

    for i, name in enumerate(CLASS_NAMES):
        print(f"{i}: {name:<20} -> {counts[i]}")

    print(f"TOTAL OBJECTS: {total}")