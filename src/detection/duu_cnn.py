import torch
import torch.nn as nn
import torchvision.models as models


class DUUResNetWithPose(nn.Module):
    def __init__(self, num_keypoints=33):
        super(DUUResNetWithPose, self).__init__()
        # Предобученный ResNet18
        self.resnet = models.resnet18(pretrained=True)
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()  # убираем последний классификационный слой

        # Для ключевых точек MediaPipe (x, y) каждого ключа
        self.fc_pose = nn.Linear(num_keypoints * 2, 64)

        # Объединение признаков изображения и позы
        self.fc_combined = nn.Linear(num_features + 64, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc_out = nn.Linear(
            128, 3
        )  # 3 класса: Не нужен, Нужен, Неправильное удержание

    def forward(self, img, keypoints):
        # Признаки изображения через ResNet
        img_features = self.resnet(img)
        # Признаки позы через полносвязный слой
        pose_features = torch.relu(self.fc_pose(keypoints))
        # Объединяем признаки
        x = torch.cat([img_features, pose_features], dim=1)
        x = torch.relu(self.fc_combined(x))
        x = self.dropout(x)
        x = self.fc_out(x)
        return x
