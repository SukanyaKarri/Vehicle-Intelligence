import yaml
from pathlib import Path
from collections import Counter, defaultdict

# 1. Check your unified data.yaml
with open("data/final_yolo_dataset/data.yaml") as f:
    final_yaml = yaml.safe_load(f)
print(f"Unified classes: {final_yaml.get('names', [])}")
print(f"Class count: {len(final_yaml.get('names', []))}")

# 2. Check every source dataset YAML
source_yamls = [
        "data/raw_datasets/Annotating vipposhan robo/data.yaml",
        "data/raw_datasets/Car Damge Seveirty Detection carDDv1l/data.yaml",
        "data/raw_datasets/Car Defect v4.v1/data.yaml",
        "data/raw_datasets/car-damage.v1i.yolov8/data.yaml"
]

for yf in source_yamls:
    with open(yf) as f:
        d = yaml.safe_load(f)
    print(f"\n{yf}: {d.get('names', [])}")

# 3. Check what actually ended up in your label files
train_dir = Path("data/final_yolo_dataset/labels/train")
class_ids = Counter()
max_class = -1
for txt in train_dir.glob("*.txt"):
    with open(txt) as f:
        for line in f:
            if line.strip():
                parts = line.strip().split()
                cid = int(parts[0])
                class_ids[cid] += 1
                if cid > max_class:
                    max_class = cid

print(f"\nMax class ID found in train labels: {max_class}")
print(f"Class distribution from labels: {dict(sorted(class_ids.items()))}")

