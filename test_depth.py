from models.yolo_damage_model import detect_damage_yolo
from models.severity_model import predict_severity
from models.damage_model_type import analyze_damage_depth, guided_backprop

import numpy as np
import matplotlib.pyplot as plt
import cv2

# PATH (KEEP AS STRING)
image_path = r"E:\E drive\Python Practice\Udemy_DA_python\AI-ML-Intersnship-Vehicle Damage Detection Project\damage_type_data\val\dent\29_45.jpg"

# Read image separately
image = cv2.imread(image_path)

# STEP 1: YOLO detection
detections = detect_damage_yolo(image_path)

print("Total detections:", len(detections))
print("----------------------")

# STEP 2: Loop each damage
for det in detections:
    x1, y1, x2, y2 = det["bbox"]

    crop = image[y1:y2, x1:x2]

    # CNN severity
    severity, conf = predict_severity(crop)

    # Depth per bbox (IMPORTANT FIX)
    depth_info = analyze_damage_depth(image_path, bbox=det["bbox"])

    print("Damage:", det["label"])
    print("Severity:", severity)
    print("Confidence:", conf)
    print("Depth score:", depth_info["depth_score"])
    print("----------------------")

# ---------------- VISUALS ---------------- #

# Use FIRST detection for visualization
if detections:
    vis_output = analyze_damage_depth(image_path, bbox=detections[0]["bbox"])
else:
    vis_output = analyze_damage_depth(image_path)

# Guided Backprop
gb = guided_backprop(image_path)
gb_img = np.transpose(gb, (1, 2, 0))
gb_img = np.uint8(255 * gb_img)

cv2.imshow("Guided Backprop", gb_img)
cv2.waitKey(0)
cv2.destroyAllWindows()


def show_all_outputs(image_path, output):
    original = cv2.imread(image_path)
    original = cv2.resize(original, (224, 224))

    heatmap = output.get("heatmap")
    mask = output.get("mask")
    depth = output.get("depth")
    damage_depth = output.get("damage_depth")
    overlay = output.get("overlay")

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Original"); axes[0, 0].axis("off")

    if heatmap is not None:
        heatmap_resized = cv2.resize(heatmap, (224, 224))
        axes[0, 1].imshow(cv2.cvtColor(heatmap_resized, cv2.COLOR_BGR2RGB))
    else:
        axes[0, 1].imshow(np.zeros_like(original))
    axes[0, 1].set_title("Grad-CAM"); axes[0, 1].axis("off")

    axes[0, 2].imshow(mask if mask is not None else np.zeros((224,224)), cmap='gray')
    axes[0, 2].set_title("Mask"); axes[0, 2].axis("off")

    axes[1, 0].imshow(depth if depth is not None else np.zeros((224,224)), cmap='gray')
    axes[1, 0].set_title("Depth"); axes[1, 0].axis("off")

    axes[1, 1].imshow(damage_depth if damage_depth is not None else np.zeros((224,224)), cmap='gray')
    axes[1, 1].set_title("Damage Depth"); axes[1, 1].axis("off")

    if overlay is not None:
        axes[1, 2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    else:
        axes[1, 2].imshow(np.zeros_like(original))
    axes[1, 2].set_title("Overlay"); axes[1, 2].axis("off")

    plt.suptitle(f"Depth Score: {output.get('depth_score')}", fontsize=14)
    plt.tight_layout()
    plt.show()


show_all_outputs(image_path, vis_output)