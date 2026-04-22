import torch
from torchvision import models, transforms
from PIL import Image
import io

# load model
checkpoint = torch.load("binary_model.pth", map_location="cpu")

class_names = checkpoint["classes"]

model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 2)

model.load_state_dict(checkpoint["model_state"])
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

from PIL import Image

def detect_clean_or_damage(image_path):

    # ALWAYS expect file path
    img = Image.open(image_path)

    img = img.convert("RGB")
    img = transform(img)
    img = img.unsqueeze(0)

    with torch.no_grad():
        output = model(img)
        pred = torch.argmax(output).item()

    return "clean" if pred == 0 else "damaged"