from models.damage_model_type import generate_heatmap,guided_gradcam
import cv2
import numpy as np

# image path
image_path = r"E:\E drive\Python Practice\Udemy_DA_python\AI-ML-Intersnship-Vehicle Damage Detection Project\damage_type_data\val\tire flat\665_1013.jpg" 
cam,heatmap = generate_heatmap(image_path)

print(type(heatmap))
print(heatmap)

if heatmap is None:
    print("Heatmap is none")
else:
    print("Shape of map:", heatmap.shape)

print("--------------------___----------------------")

cv2.imshow("Grad-CAM", heatmap)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Guided Grad-CAM 
result = guided_gradcam(image_path)

# normalize to avoid errors/crashing
result = result - result.min()
if result.max() != 0:
    result = result / result.max()
result = np.uint8(255 * result)

# convertion to colors if shape<3d
if len(result.shape)==2:
    result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
elif len(result.shape)==3 and result.shape[2]==3:
    pass
else:
    raise ValueError(f"invalid shape: {result.shape}")
print("Guided shape:", result.shape)


# original
original = cv2.imread(image_path)
original = cv2.resize(original, (224,224))

#overlay
overlay = cv2.addWeighted(original, 0.6, result, 0.4, 0)


print("Overlay dtype:", overlay.dtype)
print("Overlay shape:", overlay.shape)
print("Overlay min/max:", overlay.min(), overlay.max())


print("--------------------___----------------------")

cv2.imshow("Guided Grad-CAM", overlay)
cv2.waitKey(0)
cv2.destroyAllWindows()

import matplotlib.pyplot as plt

# Visual representaion
fig,axes=plt.subplots(1,2,figsize=(12,6))
axes[0].imshow(cv2.cvtColor(heatmap,cv2.COLOR_BGR2RGB))
axes[0].set_title("Grad-CAM Heatmap")
axes[0].axis='off'

axes[1].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
axes[1].set_title("Guided Grad-CAM Overlay")
axes[1].axis("off")

plt.show()