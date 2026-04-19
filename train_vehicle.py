import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

DATA_DIR = "data/vehicle" 

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225])])


dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

class_names = dataset.classes
print("Classes:", class_names)

from torchvision.models import resnet18, ResNet18_Weights
model = resnet18(weights=ResNet18_Weights.DEFAULT)

for param in model.parameters():
    param.requires_grad = False

for param in model.layer4.parameters():
    param.requires_grad = True

#model training
model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    list(model.layer4.parameters()) + list(model.fc.parameters()),
    lr=0.0003
)

for epoch in range(6):
    for images, labels in dataloader:
        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1} done")

# save model    
torch.save({
    "model_state": model.state_dict(),
    "classes": class_names
}, "vehicle_model.pth")

print("Model saved")
