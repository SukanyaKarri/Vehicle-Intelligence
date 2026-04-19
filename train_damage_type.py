import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from collections import Counter



# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# transforms
train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),   # NEW
    transforms.RandomRotation(10),       # NEW
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# dataset paths
train_data = datasets.ImageFolder("damage_type_data/train", transform=train_transform)
val_data = datasets.ImageFolder("damage_type_data/val", transform=val_transform)

train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
val_loader = DataLoader(val_data, batch_size=16)

print("Classes:", train_data.classes)

# CLASS WEIGHTS (fix imbalance)
labels = [label for _, label in train_data.samples]
count = Counter(labels)

weights = [1.0 / count[i] for i in range(len(train_data.classes))]
class_weights = torch.tensor(weights).to(device)

# model
model = models.resnet18(pretrained=True)

#Freeze layers to avoid overfitting
for param in model.parameters():
    param.requires_grad = False
for param in model.layer4.parameters():
    param.requires_grad = True
for param in model.fc.parameters():
    param.requires_grad = True

# Training only final layer
model.fc = nn.Linear(model.fc.in_features, len(train_data.classes))
model = model.to(device)

# loss & optimizer
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=0.0003)

# training
best_acc=0

for epoch in range(15):
    model.train()
    total_loss = 0

    for i,(images, labels) in enumerate(train_loader):
        if i % 50 == 0:
            print(f"Epoch {epoch+1}, Batch {i}")
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    #validation check after each epoch to avoid overfitting

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_acc = 100 * correct / total
    print(f"Validation Accuracy: {val_acc:.2f}%")

    # save model
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save({
            "model_state": model.state_dict(),
            "classes": train_data.classes
        }, "damage_type_model.pth")
        print("Best model updated and saved!")

print(best_acc)
print("Training complete!")
