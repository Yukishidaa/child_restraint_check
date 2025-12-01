import cv2
import logging
from detection.person_detector import PersonDetector
from detection.age_classifier import AgeClassifier
from utils.config_loader import load_config

# Настройка логирования
logging.basicConfig(level=logging.INFO)


def test_on_photo(image_path, output_path="result.jpg"):
    """Тестирует систему на одном изображении"""
    print(f"🖼️ Тестирование на изображении: {image_path}")

    # Загружаем конфиг
    config = load_config("config/default.yaml")

    # Загружаем изображение
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Не удалось загрузить изображение: {image_path}")
        return

    print(f"✅ Изображение загружено: {image.shape}")

    # Инициализируем модули
    person_detector = PersonDetector(config)
    age_classifier = AgeClassifier(config)

    # Детекция людей
    print("🔍 Детекция людей...")
    people = person_detector.detect(image)
    print(f"✅ Найдено людей: {len(people)}")

    # Классификация возраста
    print("👶 Классификация возраста...")
    adults, children = age_classifier.classify(
        image, people, None
    )  # pose_estimator пока None

    print(f"📊 Результаты:")
    print(f"   Взрослые: {len(adults)}")
    print(f"   Дети: {len(children)}")

    # Визуализация результатов
    for adult in adults:
        x1, y1, x2, y2 = map(int, adult["bbox"])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)  # Зеленый - взрослый
        cv2.putText(
            image, "ADULT", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )

    for child in children:
        x1, y1, x2, y2 = map(int, child["bbox"])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 3)  # Красный - ребенок
        cv2.putText(
            image, "CHILD", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2
        )

    # Добавляем статистику
    stats_text = f"Adults: {len(adults)}, Children: {len(children)}"
    cv2.putText(
        image, stats_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
    )

    # Сохраняем результат
    cv2.imwrite(output_path, image)
    print(f"💾 Результат сохранен: {output_path}")

    # Показываем результат
    cv2.imshow("Result", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_image = "image.png"  # Замените на ваш файл
    test_on_photo(test_image)
