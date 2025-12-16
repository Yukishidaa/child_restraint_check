# src/train_duu_cnn.py
import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


class DUUDataset(Dataset):
    def __init__(self, dataset_dir, transform=None):
        self.class_map = {"NODUU": 0, "DUU": 1}
        self.images = []
        self.labels = []
        self.transform = transform

        for cls_name, cls_idx in self.class_map.items():
            cls_dir = os.path.join(dataset_dir, cls_name)
            if not os.path.exists(cls_dir):
                raise RuntimeError(f"❌ Folder not found: {cls_dir}")
            for img_name in os.listdir(cls_dir):
                if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
                    self.images.append(os.path.join(cls_dir, img_name))
                    self.labels.append(cls_idx)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (128, 128))
        img = img / 255.0
        img = torch.tensor(img, dtype=torch.float).permute(2, 0, 1)
        label = torch.tensor(self.labels[idx], dtype=torch.float)
        return img, label


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 32 * 32, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x


def train():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(BASE_DIR, "dataset", "train")

    dataset = DUUDataset(dataset_dir)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Используем устройство:", device)

    model = SimpleCNN().to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(5):
        running_loss = 0
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device).unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch + 1}, Loss: {running_loss / len(loader):.4f}")

    torch.save(model.state_dict(), os.path.join(BASE_DIR, "model_duu.pth"))
    print("✅ Модель сохранена: model_duu.pth")


if __name__ == "__main__":
    train()
