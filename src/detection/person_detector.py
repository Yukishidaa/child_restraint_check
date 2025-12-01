from ultralytics import YOLO
import logging


class PersonDetector:
    def __init__(self, config):
        self.config = config

        model_config = config["model"]["person_detection"]
        model_path = model_config["model_path"]

        self.confidence_threshold = model_config["confidence_threshold"]
        self.iou_threshold = model_config["iou_threshold"]

        # Инициализируем логгер
        self.logger = logging.getLogger(__name__)

        self.logger.info(f"Загрузка модели YOLO из: {model_path}")
        self.logger.info(
            f"Параметры: confidence={self.confidence_threshold}, iou={self.iou_threshold}"
        )

        self.model = YOLO(model_path)

        self.logger.info("Модель YOLO успешно загружена")

    def detect(self, frame):
        """Детектирует людей в кадре"""
        try:
            results = self.model(frame, verbose=False)
            people = []

            for result in results:
                for box in result.boxes:
                    if int(box.cls) == 0 and box.conf > self.confidence_threshold:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        people.append(
                            {"bbox": [x1, y1, x2, y2], "confidence": float(box.conf)}
                        )

            self.logger.debug(f"Детектировано людей: {len(people)}")
            return people

        except Exception as e:
            self.logger.error(f"Ошибка детекции людей: {e}")
            return []
