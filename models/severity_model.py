import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# ===== LOAD MODEL =====
MODEL_PATH = "severity_model.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(MODEL_PATH, map_location=device)

class_names = checkpoint["classes"]

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 3)

model.load_state_dict(checkpoint["model_state"])
model.to(device)
model.eval()

# ===== TRANSFORM =====
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ===== PREDICT FUNCTION =====
def predict_severity(crop):
    """
    crop: numpy image (from YOLO bbox)
    """
    if crop is None or crop.size == 0:
        return "unknown", 0.0

    image = Image.fromarray(crop[..., ::-1])
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

    return class_names[pred.item()], float(conf.item())