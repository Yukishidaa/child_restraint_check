import logging


class AgeClassifier:
    def __init__(self, config):
        self.logger = logging.getLogger(__name__)

        # Простые значения по умолчанию для тестирования
        self.child_height_ratio = 0.75
        self.head_ratio_threshold = 0.15

        self.logger.info("AgeClassifier инициализирован с значениями по умолчанию")

    def classify(self, frame, people_boxes, pose_estimator):
        """Классифицирует людей на взрослых и детей"""
        adults = []
        children = []

        self.logger.info(f"Начата классификация {len(people_boxes)} людей")

        if len(people_boxes) == 0:
            return adults, children

        for person in people_boxes:
            if self._is_child_by_size(person, frame.shape):
                children.append(person)
                self.logger.debug("Классифицирован как ребенок")
            else:
                adults.append(person)
                self.logger.debug("Классифицирован как взрослый")

        self.logger.info(
            f"Классификация завершена: взрослых={len(adults)}, детей={len(children)}"
        )
        return adults, children

    def _is_child_by_size(self, person, frame_shape):
        """Простая классификация по размеру bounding box"""
        x1, y1, x2, y2 = person["bbox"]
        height = y2 - y1
        frame_height = frame_shape[0]

        # Относительная высота человека в кадре
        relative_height = height / frame_height

        is_child = relative_height < 0.3

        self.logger.debug(
            f"Высота bbox: {height}, относительная высота: {relative_height:.2f}, ребенок: {is_child}"
        )
        return is_child
