from PIL import Image
import io
import torch
from torchvision import models, transforms
import cv2
import numpy as np

import torch.nn.functional as F

class GuidedReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return torch.relu(input)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()

        grad_input[input < 0] = 0
        grad_input[grad_output < 0] = 0

        return grad_input
    

#def detect_damage_type_from_path(image_path):
    #from PIL import Image
    #image = Image.open(image_path).convert("RGB")
    #image = transform(image).unsqueeze(0)

    #with torch.no_grad():
        #outputs = model(image)

    #_, predicted = torch.max(outputs, 1)
    #return class_names[predicted.item()]


def guided_relu_hook(module, grad_input, grad_output):
    # grad_input is a tuple
    return (torch.clamp(grad_input[0], min=0),)

def replace_relu(module):
    for name, child in module.named_children():
        if isinstance(child, torch.nn.ReLU):
            new_relu = torch.nn.ReLU(inplace=False)
            module._modules[name] = new_relu

            # attach hook for backward control
            new_relu.register_full_backward_hook(guided_relu_hook)

        else:
            replace_relu(child)
    

# load model
checkpoint = torch.load("damage_type_model.pth", map_location="cpu")

class_names = checkpoint["classes"]
print(class_names)

model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))

model.load_state_dict(checkpoint["model_state"])
model.eval()

replace_relu(model)

# Grad-CAM storage
features = []
gradients = []

print("Features length:", len(features))
print("Gradients length:", len(gradients))

def forward_hook(module, input, output):
    features.append(output)

def backward_hook(module, grad_in, grad_out):
    gradients.append(grad_out[0])

    

# Hook last conv layer
target_layer = model.layer4[-1].conv2
target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

# transform
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def detect_damage_type(image_path):
    
    image = Image.open(image_path).convert("RGB")

    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
    
    #Step 1: Convert to probabilities
    probs = torch.softmax(outputs, dim=1)

    #Step 2: Get best class + confidence
    max_prob, predicted = torch.max(probs, 1)

    confidence = float(max_prob.item())
    result = class_names[predicted.item()] if predicted.item() < len(class_names) else "unknown"

    print(f"Predicted: {result}, Confidence: {confidence:.3f}")

    #Step 3: Apply threshold
    low_conf_threshold=0.3
    damage_threshold = 0.5   # Tune 

    if confidence < low_conf_threshold:
        return {"label": "no_damage", "confidence": confidence}
    elif confidence<damage_threshold:
        return {"label":result,"confidence":confidence} #for border line 
    else:
        return {"label":result,"confidence":confidence}


#making changes to fix git prob
def generate_heatmap(image_path):
    import cv2
    
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0)

    input_tensor.requires_grad = True

    features.clear()
    gradients.clear()

    output = model(input_tensor)
    pred_class = output.argmax()

    model.zero_grad()

    
    output[0, pred_class].backward()

    probs = torch.softmax(output, dim=1)

    print("\nClass probabilities:")
    for i, p in enumerate(probs[0]):
        print(class_names[i], ":", float(p.detach()))


    grads = gradients[0].detach().numpy()[0]
    fmap = features[0].detach().numpy()[0]
    
    
    print("Predicted class:", class_names[pred_class.item()])
    print("Grad max:", np.max(grads))
    print("Feature max:", np.max(fmap))

    weights = np.mean(grads, axis=(1,2))

    cam = np.zeros(fmap.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * fmap[i]

    cam = np.maximum(cam, 0)

    if cam.max() != 0:
        cam = cam / cam.max()

    heatmap = cv2.resize(cam, (224,224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    img = cv2.imread(image_path)

    if img is None:
        print(" Image load failed:", image_path)
        return None, None

    img = cv2.resize(img, (224,224))

    superimposed = heatmap * 0.4 + img
    superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)

    return cam, superimposed.astype(np.uint8)

def guided_backprop(image_path):
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0)

    input_tensor.requires_grad = True

    output = model(input_tensor)
    pred_class = output.argmax()

    model.zero_grad()
    
    output[0, pred_class].backward()

    guided_gradients = input_tensor.grad[0].detach().numpy()

    # normalize
    guided_gradients = guided_gradients - guided_gradients.min()
    if guided_gradients.max() != 0:
        guided_gradients = guided_gradients / guided_gradients.max()
    
    # clip to [0,1] for stability
    guided_gradients = np.clip(guided_gradients, 0, 1)
    
    return guided_gradients

def guided_gradcam(image_path):
    import cv2

    # Grad-CAM heatmap
    cam, _ = generate_heatmap(image_path)
    cam = cv2.resize(cam, (224,224))
    if np.max(cam) != 0:
        cam = cam / np.max(cam)

    # Guided backprop
    gb = guided_backprop(image_path)

    # resize guided to match
    gb = np.transpose(gb, (1, 2, 0))  # C,H,W → H,W,C
    gb = cv2.resize(gb, (224,224))

    # combine
    guided_cam = gb * cam[..., np.newaxis]

    # normalize
    guided_cam = guided_cam - guided_cam.min()
    if guided_cam.max() != 0:
        guided_cam = guided_cam / guided_cam.max()
    
    guided_cam = np.uint8(255 * guided_cam)
    guided_cam = cv2.cvtColor(guided_cam, cv2.COLOR_RGB2BGR)

    return guided_cam


def analyze_damage_depth(image_path, bbox=None):
    import cv2
    import numpy as np
    from models.depth_model import get_depth_map

    #  1. GRAD-CAM (always runs — used for overlay visual even when YOLO mask is used- visual explainabitly) 
    result = generate_heatmap(image_path)

    if result is None:
        cam, heatmap = None, None
    else:
        cam, superimposed = result
        if cam is None or np.max(cam) < 0.05:
            print("Weak Grad-CAM → fallback")
            cam, heatmap = None, None
        else:
            heatmap = superimposed

    # 2. DEPTH MAP 
    depth = get_depth_map(image_path)
    depth_score = float(np.var(depth)) if depth is not None else 0

    if depth is None:
        return {
            "result":         "Depth error",
            "depth_score":    0,
            "severity_signal": "none",
            "heatmap":        None,
            "mask":           None,
            "depth":          None,
            "damage_depth":   None,
            "overlay":        None,
        }

    #  3. MASK CREATION (priority_flow: YOLO bbox > GradCAM > full image) 
    
    region_reliable = True

    if bbox is not None:
        # YOLO bbox → scale from original image coords to depth map coords
        try:
            orig = cv2.imread(image_path)
            if orig is not None:
                scale_x = depth.shape[1] / orig.shape[1]
                scale_y = depth.shape[0] / orig.shape[0]
                x1 = int(bbox[0] * scale_x)
                y1 = int(bbox[1] * scale_y)
                x2 = int(bbox[2] * scale_x)
                y2 = int(bbox[3] * scale_y)
            else:
                x1, y1, x2, y2 = bbox 

            mask = np.zeros(depth.shape[:2], dtype=np.uint8)
            mask[y1:y2, x1:x2] = 255
            severity_signal = "yolo+depth"
            print("Mask source: YOLO bbox")

        except Exception as e:
            print("YOLO mask failed → fallback to GradCAM:", e)
            bbox = None  # drop into GradCAM path below

    if bbox is None:
        if heatmap is not None:
            try:
                cam_resized = cv2.resize(cam, (depth.shape[1], depth.shape[0]))
                cam_resized = (cam_resized - cam_resized.min()) / (cam_resized.max() - cam_resized.min() + 1e-8)
                cam_resized = (cam_resized * 255).astype(np.uint8)

                thresh = int(np.max(cam_resized) * 0.26)
                _, mask = cv2.threshold(cam_resized, thresh, 255, cv2.THRESH_BINARY)
                mask = cv2.GaussianBlur(mask, (9, 9), 0)
                _, mask = cv2.threshold(mask, 50, 255, cv2.THRESH_BINARY)
                kernel = np.ones((4, 4), np.uint8)
                mask = cv2.dilate(mask, kernel, iterations=2)
                severity_signal = "hybrid"
                print("Mask source: GradCAM")

            except Exception as e:
                print("GradCAM mask failed → full image fallback:", e)
                mask = np.ones(depth.shape[:2], dtype=np.uint8) * 255
                severity_signal = "depth-driven"
                region_reliable = False
        else:
            mask = np.ones(depth.shape[:2], dtype=np.uint8) * 255
            severity_signal = "depth-driven"
            region_reliable = False
            print("Mask source: full image (no YOLO, no GradCAM)")

    # ── 4. MASK SAFETY CHECKS ───────────────────────────────────
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)

    if mask.shape != depth.shape[:2]:
        mask = cv2.resize(mask, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST)

    if np.count_nonzero(mask) == 0:
        print("Empty mask → full image fallback")
        mask = np.ones(depth.shape[:2], dtype=np.uint8) * 255
        region_reliable = False

    # ── 5. DAMAGE DEPTH ─────────────────────────────────────────
    damage_depth = cv2.bitwise_and(depth, depth, mask=mask)
    values = damage_depth[damage_depth > 0]

    if len(values) == 0:
        return {
            "result":          "No damage region detected",
            "depth_score":     depth_score,
            "severity_signal": severity_signal,
            "heatmap":         heatmap,
            "mask":            mask,
            "depth":           depth,
            "damage_depth":    damage_depth,
            "overlay":         None,
            "region_reliable": False,
        }

    # ── 6. VARIANCE → SEVERITY ──────────────────────────────────
    variance = float(np.var(values))
    print(f"Depth variance: {variance:.2f}  |  mask source: {severity_signal}")

    if variance > 500:
        result_text = "Severe damage"
    elif variance > 200:
        result_text = "Moderate damage"
    else:
        result_text = "Surface damage"

    # ── 7. OVERLAY (visual) ─────────────────────────────────────
    original = cv2.imread(image_path)
    original = cv2.resize(original, (224, 224))

    if heatmap is not None:
        try:
            heatmap_resized = cv2.resize(heatmap, (224, 224))
            overlay = cv2.addWeighted(original, 0.6, heatmap_resized, 0.4, 0)
        except Exception:
            overlay = original.copy()
    else:
        overlay = original.copy()

    # ── 8. OUTPUT ───────────────────────────────────────────────
    return {
        "result":          result_text,
        "depth_score":     depth_score,
        "severity_signal": severity_signal,
        "heatmap":         heatmap,
        "mask":            mask,
        "depth":           depth,
        "damage_depth":    damage_depth,
        "overlay":         overlay,
        "region_reliable": region_reliable,
    }