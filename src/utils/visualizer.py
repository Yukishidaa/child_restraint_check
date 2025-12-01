import cv2


class ResultVisualizer:
    def __init__(self, config):
        self.config = config

    def draw_detections(self, frame, adults, children):
        """Визуализирует результаты детекции"""
        # Рисуем взрослых (зеленый)
        for adult in adults:
            x1, y1, x2, y2 = map(int, adult["bbox"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                "Adult",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        # Рисуем детей (красный)
        for child in children:
            x1, y1, x2, y2 = map(int, child["bbox"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame,
                "Child",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

        # Добавляем статистику
        stats_text = f"Adults: {len(adults)}, Children: {len(children)}"
        cv2.putText(
            frame, stats_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
        )

        return frame

    def draw_pose(self, frame, person):
        """Рисует скелет позы человека"""
        if not person.get("keypoints"):
            return frame

        # Соединяем линии скелета
        connections = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 7),  # Лицо
            (0, 4),
            (4, 5),
            (5, 6),
            (6, 8),  # Руки
            (9, 10),  # Плечи
            (11, 12),
            (11, 13),
            (13, 15),  # Левая рука
            (12, 14),
            (14, 16),  # Правая рука
            (11, 23),
            (12, 24),  # Торс
            (23, 24),
            (23, 25),
            (25, 27),  # Левая нога
            (24, 26),
            (26, 28),  # Правая нога
        ]

        for start, end in connections:
            if start in person["keypoints"] and end in person["keypoints"]:
                start_point = person["keypoints"][start]
                end_point = person["keypoints"][end]

                if start_point["visibility"] > 0.5 and end_point["visibility"] > 0.5:
                    start_pos = (int(start_point["x"]), int(start_point["y"]))
                    end_pos = (int(end_point["x"]), int(end_point["y"]))
                    cv2.line(frame, start_pos, end_pos, (255, 0, 0), 2)

        return frame
