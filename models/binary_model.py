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

def detect_clean_or_damage(image):
    image.file.seek(0)  # IMPORTANT
    image_bytes = image.file.read()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)

    _, predicted = torch.max(outputs, 1)

    return class_names[predicted.item()]