import logging


class AgeClassifier:
    def __init__(self, config):
        self.logger = logging.getLogger(__name__)

        age_cfg = config.get("model", {}).get("age_classification", {})

        self.bbox_child_ratio = age_cfg.get("child_height_ratio_threshold", 0.6)
        self.head_body_ratio_child = age_cfg.get("head_ratio_threshold", 0.18)

        self.logger.info("AgeClassifier (robust) инициализирован")

    def classify(self, frame, people, pose_estimator=None):
        adults, children = [], []
        frame_h = frame.shape[0]

        for p in people:
            score = 0
            x1, y1, x2, y2 = p["bbox"]
            bbox_h = y2 - y1
            bbox_ratio = bbox_h / frame_h

            # ─────────────────────────────
            # 1️⃣ Pose-based posture
            # ─────────────────────────────
            is_sitting = False
            keypoints = None

            if pose_estimator:
                keypoints = pose_estimator.estimate_pose(frame, p["bbox"])
                if keypoints:
                    p["keypoints"] = keypoints
                    hip = keypoints.get(23) or keypoints.get(24)
                    knee = keypoints.get(25) or keypoints.get(26)
                    if hip and knee:
                        if abs(hip["y"] - knee["y"]) < 0.25 * bbox_h:
                            is_sitting = True

            # ─────────────────────────────
            # 2️⃣ BBOX (weak signal)
            # ─────────────────────────────
            if bbox_ratio < self.bbox_child_ratio:
                score += 1
            else:
                score -= 1

            # ─────────────────────────────
            # 3️⃣ Height ONLY if standing
            # ─────────────────────────────
            if keypoints and not is_sitting:
                nose = keypoints.get(0)
                ankle_l = keypoints.get(27)
                ankle_r = keypoints.get(28)
                if nose and ankle_l and ankle_r:
                    height = abs(((ankle_l["y"] + ankle_r["y"]) / 2) - nose["y"])
                    if height < 0.55 * bbox_h:
                        score += 1
                    else:
                        score -= 1

            # ─────────────────────────────
            # 4️⃣ Head-body ratio (soft)
            # ─────────────────────────────
            if keypoints:
                nose = keypoints.get(0)
                shoulder = keypoints.get(11) or keypoints.get(12)
                if nose and shoulder:
                    head_ratio = abs(shoulder["y"] - nose["y"]) / bbox_h
                    if head_ratio > self.head_body_ratio_child:
                        score += 0.5
                    else:
                        score -= 0.5

            # ─────────────────────────────
            # 5️⃣ Decision
            # ─────────────────────────────
            if score > 0:
                p["age"] = "child"
                p["age_score"] = score
                children.append(p)
            else:
                p["age"] = "adult"
                p["age_score"] = score
                adults.append(p)

        return adults, children
