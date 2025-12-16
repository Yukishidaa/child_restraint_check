import os
import cv2
import torch
import logging
from detection.person_detector import PersonDetector
from detection.pose_estimator import PoseEstimator
from detection.duu_cnn import DUUResNetWithPose
from utils.config_loader import load_config
from utils.keypoints_utils import keypoints_to_tensor
from torchvision import transforms

logging.basicConfig(level=logging.INFO)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    logger = logging.getLogger(__name__)
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    CONFIG_PATH = os.path.join(BASE_DIR, "config", "default.yaml")
    config = load_config(CONFIG_PATH)

    person_detector = PersonDetector(config)
    pose_estimator = PoseEstimator()
    model = DUUResNetWithPose().to(device)
    model.eval()  # inference mode

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize((224, 224)),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Не удалось открыть камеру")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        people = person_detector.detect(frame)

        for person in people:
            # Pose
            keypoints = pose_estimator.estimate_pose(frame, person["bbox"])
            person["keypoints"] = keypoints

            # Crop
            x1, y1, x2, y2 = map(int, person["bbox"])
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            img_tensor = transform(crop).unsqueeze(0).to(device)

            # Keypoints tensor
            keypoints_tensor = (
                keypoints_to_tensor(keypoints or {}, person["bbox"])
                .unsqueeze(0)
                .to(device)
            )

            # CNN prediction
            with torch.no_grad():
                output = model(img_tensor, keypoints_tensor)
                person["duu_class"] = output.argmax(dim=1).item()

            # Draw
            color = [(0, 255, 0), (0, 0, 255), (0, 255, 255)][person["duu_class"]]
            label = ["No DUU", "DUU", "Incorrect"][person["duu_class"]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )

        cv2.imshow("DUU Monitoring CNN", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
