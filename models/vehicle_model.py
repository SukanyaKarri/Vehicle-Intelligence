from PIL import Image 
import io
import torch
from torchvision import models, transforms



# load saved model
checkpoint = torch.load("vehicle_model.pth", map_location="cpu")

class_names = checkpoint["classes"]

model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))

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

def detect_vehicle(image_path):
    
    image = Image.open(image_path).convert("RGB")

    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)

    probs=torch.softmax(outputs,dim=1)

    _, predicted = torch.max(outputs, 1)

    confidence=float(probs[0][predicted.item()])

    return class_names[predicted.item()],confidence


