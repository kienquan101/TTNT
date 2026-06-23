import os
import time

import joblib
import pandas as pd

from src.core.plank_features import get_plank_features


MODEL_PATH = os.path.join("models", "plank_posture_rf.pkl")


LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28


class PlankAnalyzer:
    def __init__(self):
        self.correct_seconds = 0.0
        self.stage = "waiting"
        self.last_time = time.time()

        self.MIN_VISIBILITY = 0.50

        self.model = None
        self.feature_cols = None

        if os.path.exists(MODEL_PATH):
            model_data = joblib.load(MODEL_PATH)
            self.model = model_data["model"]
            self.feature_cols = model_data["features"]
            print(f"Loaded plank model: {MODEL_PATH}")
        else:
            print(f"Khong tim thay model plank: {MODEL_PATH}")
            print("Hay train truoc: python -m src.data.train_plank_model")

    def _visibility(self, landmark):
        return getattr(landmark, "visibility", 1.0)

    def _full_body_visible(self, landmarks):
        required_points = [
            LEFT_SHOULDER,
            RIGHT_SHOULDER,
            LEFT_ELBOW,
            RIGHT_ELBOW,
            LEFT_WRIST,
            RIGHT_WRIST,
            LEFT_HIP,
            RIGHT_HIP,
            LEFT_KNEE,
            RIGHT_KNEE,
            LEFT_ANKLE,
            RIGHT_ANKLE,
        ]

        visibility_values = []

        for idx in required_points:
            lm = landmarks[idx]
            visibility_values.append(self._visibility(lm))

            if lm.x < 0 or lm.x > 1 or lm.y < 0 or lm.y > 1:
                return False, 0.0

        visibility_min = min(visibility_values)

        if visibility_min < self.MIN_VISIBILITY:
            return False, visibility_min

        return True, visibility_min

    def reset_timer(self):
        self.correct_seconds = 0.0
        self.stage = "waiting"
        self.last_time = time.time()

    def predict_label(self, features):
        if self.model is None:
            return "no_model"

        X = pd.DataFrame(
            [[features[col] for col in self.feature_cols]],
            columns=self.feature_cols,
        )

        return self.model.predict(X)[0]

    def analyze(self, landmarks):
        now = time.time()
        delta_time = now - self.last_time
        self.last_time = now

        full_body_ok, visibility_min = self._full_body_visible(landmarks)

        if not full_body_ok:
            self.stage = "need_full_body"

            return {
                "hold_seconds": round(self.correct_seconds, 1),
                "stage": self.stage,
                "label": "no_full_body",
                "body_angle": 0,
                "shoulder_angle": 0,
                "elbow_angle": 0,
                "hip_height": 0,
                "visibility_min": round(visibility_min, 2),
                "form_ok": False,
                "feedback": "Camera chưa thấy rõ toàn thân, hãy đặt camera xa hơn",
            }

        features = get_plank_features(landmarks)

        label = self.predict_label(features)

        # ==========================
        # LOGIC ĐẾM GIÂY PLANK
        # ==========================

        if label == "correct":
            self.correct_seconds += delta_time
            self.stage = "holding"
        else:
            self.stage = "paused"

        feedback_map = {
            "correct": "Plank đúng, tiếp tục giữ",
            "hip_low": "Hông bị võng xuống, nâng hông lên",
            "hip_high": "Hông quá cao, hạ hông xuống",
            "shoulder_forward": "Vai đang đổ quá trước, đưa vai về đúng vị trí",
            "no_model": "Chưa có model plank, hãy train trước",
        }

        feedback = feedback_map.get(label, f"Tư thế: {label}")

        return {
            "hold_seconds": round(self.correct_seconds, 1),
            "stage": self.stage,
            "label": label,
            "body_angle": round(features["body_angle"], 2),
            "shoulder_angle": round(features["shoulder_angle"], 2),
            "elbow_angle": round(features["elbow_angle"], 2),
            "hip_height": round(features["hip_height"], 4),
            "visibility_min": round(visibility_min, 2),
            "form_ok": label == "correct",
            "feedback": feedback,
        }