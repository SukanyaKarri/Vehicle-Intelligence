from models.damage_model_type import analyze_damage_depth,guided_backprop
import matplotlib.pyplot as plt
import cv2
import numpy as np

# PATH
image_path =r"E:\E drive\Python Practice\Udemy_DA_python\AI-ML-Intersnship-Vehicle Damage Detection Project\data\CarDD_release_Dataset\CarDD_release\CarDD_SOD\CarDD-TE\CarDD-TE-Image\000012.jpg"

output = analyze_damage_depth(image_path)



print("Damage severity:", output["result"])
print("Output keys:", output.keys())

print("----------------______--------------------")

# --- Guided Backprop visualization ---
gb = guided_backprop(image_path)
gb_img = np.transpose(gb, (1, 2, 0))
gb_img = np.uint8(255 * gb_img)
cv2.imshow("Guided Backprop", gb_img)
cv2.waitKey(0)
cv2.destroyAllWindows()

def show_all_outputs(image_path, output):
    original = cv2.imread(image_path)

    if original is None:
        print("Image load failed ")
        return

    original = cv2.resize(original, (224, 224))

    heatmap = output["heatmap"]
    mask = output["mask"]
    depth = output["depth"]
    damage_depth = output["damage_depth"]
    overlay = output["overlay"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    # Row 1
    axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Original"); axes[0, 0].axis("off")

    if isinstance(heatmap, np.ndarray) and heatmap.size > 0:
        try:
            heatmap_resized = cv2.resize(heatmap, (224, 224))
            axes[0, 1].imshow(cv2.cvtColor(heatmap_resized, cv2.COLOR_BGR2RGB))
        except:
            print("Heatmap invalid → showing blank")
            axes[0, 1].imshow(np.zeros_like(original))
    else:
        print("Heatmap is None or invalid")
        axes[0, 1].imshow(np.zeros_like(original))
        
    axes[0, 1].set_title("Grad-CAM"); axes[0, 1].axis("off")
    axes[0, 2].imshow(mask, cmap='gray')
    axes[0, 2].set_title("Mask"); axes[0, 2].axis("off")

    # Row 2
    if depth is not None:
        axes[1, 0].imshow(depth, cmap='gray')
    else:
        axes[1, 0].imshow(np.zeros((224,224)))
    
    axes[1, 0].set_title("Depth"); axes[1, 0].axis("off")

    axes[1, 1].imshow(damage_depth, cmap='gray')
    axes[1, 1].set_title("Damage Depth"); axes[1, 1].axis("off")

    if isinstance(overlay, np.ndarray) and overlay.size > 0:
        try:
            axes[1, 2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        except:
            print("Overlay invalid → blank")
            axes[1, 2].imshow(np.zeros_like(original))
    else:
        axes[1, 2].imshow(np.zeros_like(original))
   
    
    plt.suptitle(f"Result: {output['result']}", fontsize=14)    
    plt.tight_layout()
    plt.show()



show_all_outputs(image_path, output)


