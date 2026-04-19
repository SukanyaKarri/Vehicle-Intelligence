import torch
import cv2
import numpy as np

# load MiDaS
model_type = "MiDaS_small"

midas = torch.hub.load("intel-isl/MiDaS", model_type)
midas.eval()

# load transforms
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform


def get_depth_map(image_path):
    img = cv2.imread(image_path)

    if img is None:
        print("Image not loaded ")
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    input_batch = transform(img_rgb)
    if input_batch.ndim == 3:  
        input_batch = input_batch.unsqueeze(0)

    with torch.no_grad():
        prediction = midas(input_batch)

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()

    # normalize
    depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())

    depth_map = (depth_map * 255).astype(np.uint8)

    return depth_map