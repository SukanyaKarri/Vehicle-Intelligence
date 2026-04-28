import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights
from collections import Counter
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np


# ===== PATHS =====
DATA_DIR = "severity_data"
MODEL_SAVE_PATH = "severity_model.pth"

# ===== DEVICE =====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== TRANSFORMS =====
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

# ===== DATASET =====
train_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=transform)
val_dataset   = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=16, shuffle=False)

class_names = train_dataset.classes
print("Classes:", class_names)

# ===== MODEL =====
model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

# Freeze all layers
for param in model.parameters():
    param.requires_grad = False

# Unfreeze last block (important)
for param in model.layer4.parameters():
    param.requires_grad = True

# Replace final layer
model.fc = nn.Linear(model.fc.in_features, 3)

model = model.to(device)

# ===== LOSS + OPTIMIZER =====
label_list = [label for _, label in train_dataset.samples]
count = Counter(label_list)

weights = [1.0 / count[i] for i in range(3)]
class_weights = torch.tensor(weights).to(device)


criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(list(model.layer4.parameters())+list(model.fc.parameters()),lr=0.0001)

# ===== TRAIN LOOP =====
EPOCHS = 15
best_acc = 0
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    
    # ===== VALIDATION =====

    all_preds = []
    all_labels = []

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = 100 * correct / total

    print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {total_loss:.4f} | Val Acc: {acc:.2f}%")

    
    # 
    if acc > best_acc:
        best_acc = acc
        torch.save({
            "model_state": model.state_dict(),
            "classes": class_names
        }, MODEL_SAVE_PATH)
        print(f"  ✓ Best model saved — {acc:.2f}%")

        cm = confusion_matrix(all_labels, all_preds)
        print("\nConfusion Matrix:")
        print(cm)

        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds, target_names=class_names))

print("Best accuracy:", best_acc)


