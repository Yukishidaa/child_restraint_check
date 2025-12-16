import os
import cv2
import torch
from detection.person_detector import PersonDetector
from detection.pose_estimator import PoseEstimator
from detection.duu_cnn import DUUResNetWithPose
from utils.config_loader import load_config
from utils.keypoints_utils import keypoints_to_tensor
from torchvision import transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def test_on_photo(image_path):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    config = load_config(os.path.join(BASE_DIR, "config", "default.yaml"))

    person_detector = PersonDetector(config)
    pose_estimator = PoseEstimator()
    model = DUUResNetWithPose().to(device)
    model.eval()

    frame = cv2.imread(image_path)
    people = person_detector.detect(frame)

    for person in people:
        keypoints = pose_estimator.estimate_pose(frame, person["bbox"])
        person["keypoints"] = keypoints

        x1, y1, x2, y2 = map(int, person["bbox"])
        crop = frame[y1:y2, x1:x2]
        img_tensor = transform(crop).unsqueeze(0).to(device)
        keypoints_tensor = (
            keypoints_to_tensor(keypoints or {}, person["bbox"]).unsqueeze(0).to(device)
        )

        with torch.no_grad():
            output = model(img_tensor, keypoints_tensor)
            person["duu_class"] = output.argmax(dim=1).item()

        color = [(0, 255, 0), (0, 0, 255), (0, 255, 255)][person["duu_class"]]
        label = ["No DUU", "DUU", "Incorrect"][person["duu_class"]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("DUU Photo Test", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
