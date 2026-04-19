import os
import json
import cv2 #cv2 gives load on cpu so using colab for testing

# 🔹 PATHS (update if needed)
images_path = r"E:\E drive\Python Practice\Udemy_DA_python\AI-ML-Intersnship-Vehicle Damage Detection Project\data\CarDD_release_Dataset\CarDD_release\CarDD_COCO\train2017"
annotation_path = r"E:\E drive\Python Practice\Udemy_DA_python\AI-ML-Intersnship-Vehicle Damage Detection Project\data\CarDD_release_Dataset\CarDD_release\CarDD_COCO\annotations\instances_train2017.json"
output_path = r"damage_type_data/train"

os.makedirs(output_path, exist_ok=True)

# load json
with open(annotation_path) as f:
    data = json.load(f)

# category mapping
categories = {cat['id']: cat['name'] for cat in data['categories']}

# image mapping
images = {img['id']: img['file_name'] for img in data['images']}

count = 0

for ann in data['annotations']:
    img_id = ann['image_id']
    category_id = ann['category_id']
    bbox = ann['bbox']

    label = categories[category_id]

    img_file = images[img_id]
    img_path = os.path.join(images_path, img_file)

    if not os.path.exists(img_path):
        continue

    img = cv2.imread(img_path)
    if img is None:
        continue

    x, y, w, h = map(int, bbox)
    crop = img[y:y+h, x:x+w]

    # skip invalid crops
    if crop.size == 0:
        continue

    label_folder = os.path.join(output_path, label)
    os.makedirs(label_folder, exist_ok=True)

    save_path = os.path.join(label_folder, f"{img_id}_{count}.jpg")
    cv2.imwrite(save_path, crop)

    count += 1

print("Extraction done. Total crops:", count)