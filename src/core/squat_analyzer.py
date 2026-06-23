import os

import joblib
import pandas as pd

from src.core.squat_features import get_squat_features


MODEL_PATH = os.path.join("models", "squat_posture_rf.pkl")


LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28


class SquatAnalyzer:
    def __init__(self):
        self.count = 0
        self.stage = "waiting"

        self.has_been_up = False
        self.bottom_reached = False

        self.up_stable_frames = 0
        self.down_stable_frames = 0
        self.cooldown_frames = 0

        # Ngưỡng góc gối để đếm squat
        self.UP_KNEE_THRESHOLD = 160
        self.DOWN_KNEE_THRESHOLD = 115

        # Cần giữ ổn định vài frame mới tính là lên/xuống
        self.STABLE_FRAME_REQUIRED = 5

        # Sau khi đếm 1 rep, chờ vài frame để tránh đếm trùng
        self.COUNT_COOLDOWN = 12

        # Nếu thấp hơn ngưỡng này thì coi như không thấy rõ toàn thân
        self.MIN_VISIBILITY = 0.55

        self.model = None
        self.feature_cols = None

        if os.path.exists(MODEL_PATH):
            model_data = joblib.load(MODEL_PATH)
            self.model = model_data["model"]
            self.feature_cols = model_data["features"]
            print(f"Loaded squat model: {MODEL_PATH}")
        else:
            print(f"Khong tim thay model squat: {MODEL_PATH}")
            print("Neu chua train, chay: python -m src.data.train_squat_model")

    def _visibility(self, landmark):
        return getattr(landmark, "visibility", 1.0)

    def _full_body_visible(self, landmarks):
        """
        Chỉ cho đếm khi thấy rõ vai, hông, gối, cổ chân.
        Nếu camera chỉ thấy mặt/ngực thì không đếm.
        """
        required_points = [
            LEFT_SHOULDER,
            RIGHT_SHOULDER,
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

            # Nếu landmark nằm ngoài khung hình thì không đáng tin
            if lm.x < 0 or lm.x > 1 or lm.y < 0 or lm.y > 1:
                return False, 0.0

        visibility_min = min(visibility_values)

        if visibility_min < self.MIN_VISIBILITY:
            return False, visibility_min

        return True, visibility_min

    def _reset_motion_state(self):
        """
        Reset trạng thái chuyển động, nhưng không reset count.
        Dùng khi camera không thấy rõ toàn thân.
        """
        self.stage = "need_full_body"
        self.has_been_up = False
        self.bottom_reached = False
        self.up_stable_frames = 0
        self.down_stable_frames = 0
        self.cooldown_frames = 0

    def reset_count(self):
        """
        Có thể gọi hàm này nếu muốn reset số lần squat về 0.
        """
        self.count = 0
        self.stage = "waiting"
        self.has_been_up = False
        self.bottom_reached = False
        self.up_stable_frames = 0
        self.down_stable_frames = 0
        self.cooldown_frames = 0

    def predict_label(self, features):
        if self.model is None:
            return "no_model"

        # Dùng DataFrame để tránh warning:
        # X does not have valid feature names
        X = pd.DataFrame(
            [[features[col] for col in self.feature_cols]],
            columns=self.feature_cols,
        )

        return self.model.predict(X)[0]

    def analyze(self, landmarks):
        full_body_ok, visibility_min = self._full_body_visible(landmarks)

        if not full_body_ok:
            self._reset_motion_state()

            return {
                "count": self.count,
                "stage": self.stage,
                "label": "no_full_body",
                "knee_angle": 0,
                "hip_angle": 0,
                "torso_angle": 0,
                "visibility_min": round(visibility_min, 2),
                "form_ok": False,
                "feedback": "Camera chưa thấy rõ toàn thân, hãy đứng xa camera hơn",
            }

        features = get_squat_features(landmarks)

        knee_angle = features["knee_angle"]
        hip_angle = features["hip_angle"]
        torso_angle = features["torso_angle"]

        label = self.predict_label(features)

        if self.cooldown_frames > 0:
            self.cooldown_frames -= 1

        # ==========================
        # LOGIC ĐẾM REP SQUAT
        # ==========================

        # Tư thế đứng: gối gần thẳng
        if knee_angle > self.UP_KNEE_THRESHOLD:
            self.up_stable_frames += 1
            self.down_stable_frames = 0

            if self.up_stable_frames >= self.STABLE_FRAME_REQUIRED:
                if (
                    self.stage == "down"
                    and self.bottom_reached
                    and self.has_been_up
                    and self.cooldown_frames == 0
                ):
                    self.count += 1
                    self.cooldown_frames = self.COUNT_COOLDOWN

                self.stage = "up"
                self.has_been_up = True
                self.bottom_reached = False

        # Tư thế xuống: gối gập đủ sâu
        elif knee_angle < self.DOWN_KNEE_THRESHOLD:
            self.down_stable_frames += 1
            self.up_stable_frames = 0

            if self.down_stable_frames >= self.STABLE_FRAME_REQUIRED:
                if self.has_been_up:
                    self.stage = "down"
                    self.bottom_reached = True

        # Đang di chuyển giữa lên/xuống
        else:
            self.up_stable_frames = 0
            self.down_stable_frames = 0

            if self.stage not in ["up", "down"]:
                self.stage = "middle"

        # ==========================
        # FEEDBACK TƯ THẾ
        # ==========================

        feedback_map = {
            "correct": "Squat đúng, tiếp tục",
            "knee_forward": "Gối đang đổ quá xa về trước",
            "back_bent": "Lưng đang bị gù hoặc thân đổ sai",
            "not_low_enough": "Bạn chưa xuống đủ thấp",
            "no_model": "Chưa có model, chỉ đang đếm theo góc gối",
        }

        feedback = feedback_map.get(label, f"Tư thế: {label}")

        return {
            "count": self.count,
            "stage": self.stage,
            "label": label,
            "knee_angle": round(knee_angle, 2),
            "hip_angle": round(hip_angle, 2),
            "torso_angle": round(torso_angle, 2),
            "visibility_min": round(visibility_min, 2),
            "form_ok": label == "correct" or label == "no_model",
            "feedback": feedback,
        }