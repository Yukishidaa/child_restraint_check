import torch


def keypoints_to_tensor(keypoints, bbox):
    """
    Преобразует ключевые точки в вектор (x1, y1, x2, y2...) нормализованный по bbox
    """
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    tensor = []
    for i in range(33):  # MediaPipe Pose 33 точки
        if i in keypoints:
            k = keypoints[i]
            tensor.append((k["x"] - x1) / width)
            tensor.append((k["y"] - y1) / height)
        else:
            tensor.append(0.0)
            tensor.append(0.0)
    return torch.tensor(tensor, dtype=torch.float32)
