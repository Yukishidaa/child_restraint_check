import mediapipe as mp
import cv2


class PoseEstimator:
    def __init__(self, min_detection_confidence=0.7):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

    def estimate_pose(self, frame, bbox):
        """Оценивает позу человека в bounding box"""
        x1, y1, x2, y2 = map(int, bbox)

        # Вырезаем область человека
        person_roi = frame[y1:y2, x1:x2]
        if person_roi.size == 0:
            return None

        # Конвертируем в RGB для MediaPipe
        rgb_roi = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_roi)

        if not results.pose_landmarks:
            return None

        # Возвращаем ключевые точки
        return self._extract_keypoints(results.pose_landmarks, x1, y1)

    def _extract_keypoints(self, landmarks, offset_x, offset_y):
        """Извлекает и нормализует ключевые точки"""
        keypoints = {}
        for idx, landmark in enumerate(landmarks.landmark):
            keypoints[idx] = {
                "x": landmark.x + offset_x,
                "y": landmark.y + offset_y,
                "z": landmark.z,
                "visibility": landmark.visibility,
            }
        return keypoints

    def calculate_height(self, keypoints):
        """Вычисляет рост человека по ключевым точкам"""
        if not keypoints:
            return None

        # Нос (аппроксимация макушки)
        nose = keypoints[0]  # MediaPipe Pose Landmark 0 - нос

        # Лодыжки (среднее значение)
        left_ankle = keypoints[27]  # Левая лодыжка
        right_ankle = keypoints[28]  # Правая лодыжка

        avg_ankle_y = (left_ankle["y"] + right_ankle["y"]) / 2
        height = avg_ankle_y - nose["y"]

        return abs(height)  # Абсолютное значение
