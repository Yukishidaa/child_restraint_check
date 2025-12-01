import cv2
import logging
from detection.person_detector import PersonDetector
from detection.age_classifier import AgeClassifier
from detection.pose_estimator import PoseEstimator
from utils.config_loader import load_config

# Настройка логирования
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)


def main():
    logger = logging.getLogger(__name__)
    logger.info("Запуск системы мониторинга ДУУ...")

    try:
        # 1. Загружаем конфиг
        config = load_config("config/default.yaml")
        logger.info("Конфиг загружен")

        # 2. Инициализируем модули
        logger.info("Инициализация модулей...")
        person_detector = PersonDetector(config)
        pose_estimator = PoseEstimator()
        age_classifier = AgeClassifier(config)

        logger.info("Все модули инициализированы")

        # 3. Захват видео
        cap = cv2.VideoCapture(0)  # Веб-камера

        if not cap.isOpened():
            logger.error("❌ Не удалось открыть камеру")
            return

        logger.info("Камера открыта, начинаем обработку...")

        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error("❌ Не удалось получить кадр")
                break

            # Детекция людей
            people = person_detector.detect(frame)

            # Классификация возраста (упрощенная)
            adults, children = age_classifier.classify(frame, people, pose_estimator)

            # Визуализация
            for adult in adults:
                x1, y1, x2, y2 = map(int, adult["bbox"])
                cv2.rectangle(
                    frame, (x1, y1), (x2, y2), (0, 255, 0), 2
                )  # Зеленый - взрослый
                cv2.putText(
                    frame,
                    "Adult",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            for child in children:
                x1, y1, x2, y2 = map(int, child["bbox"])
                cv2.rectangle(
                    frame, (x1, y1), (x2, y2), (0, 0, 255), 2
                )  # Красный - ребенок
                cv2.putText(
                    frame,
                    "Child",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            # Статистика
            cv2.putText(
                frame,
                f"Adults: {len(adults)}, Children: {len(children)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
            )

            cv2.imshow("DUU Monitoring - Age Classification", frame)

            # Выход по нажатию 'q'
            if cv2.waitKey(1) & 0xFF == ord("q"):
                logger.info("Пользователь остановил программу")
                break

        cap.release()
        cv2.destroyAllWindows()

    except Exception as e:
        logger.error(f"❌ Критическая ошибка: {e}")
        import traceback

        logger.error(traceback.format_exc())

    logger.info("Завершение работы")


if __name__ == "__main__":
    main()
