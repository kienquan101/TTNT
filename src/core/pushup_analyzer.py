import os

import joblib
import pandas as pd

from src.core.pushup_image_features import get_pushup_image_features, choose_side


MODEL_PATH = os.path.join("models", "pushup_posture_rf.pkl")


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


class PushUpAnalyzer:
    def __init__(self):
        self.count = 0
        self.stage = "waiting"

        self.has_been_up = False
        self.bottom_reached = False
        self.rep_form_ok = True

        self.up_stable_frames = 0
        self.down_stable_frames = 0
        self.cooldown_frames = 0

        # Ngưỡng đếm hít đất
        self.UP_ELBOW_THRESHOLD = 150
        self.DOWN_ELBOW_THRESHOLD = 105

        # Chống nhảy số ảo
        self.STABLE_FRAME_REQUIRED = 6
        self.COUNT_COOLDOWN = 15

        # Chặn khi không thấy rõ toàn thân
        self.MIN_VISIBILITY = 0.55

        # Chặn khi chưa vào tư thế hít đất thật
        self.MIN_BODY_ANGLE_FOR_PUSHUP = 145
        self.MIN_BODY_X_SPAN = 0.25

        self.model = None
        self.feature_cols = None

        if os.path.exists(MODEL_PATH):
            model_data = joblib.load(MODEL_PATH)
            self.model = model_data["model"]
            self.feature_cols = model_data["features"]
            print(f"Loaded push-up model: {MODEL_PATH}")
        else:
            print(f"Khong tim thay model push-up: {MODEL_PATH}")
            print("Neu chua train, chay: python -m src.data.train_pushup_model")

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

    def _valid_pushup_pose(self, landmarks, features):
        """
        Chỉ cho đếm khi người dùng thật sự đang ở tư thế hít đất ngang người.
        Nếu ngồi gần camera, đứng, hoặc chỉ thấy nửa người thì không đếm.
        """
        side = choose_side(landmarks)

        shoulder = landmarks[side["shoulder"]]
        ankle = landmarks[side["ankle"]]

        body_angle = features["body_angle"]

        # Người hít đất nhìn ngang phải trải dài theo trục ngang camera.
        body_x_span = abs(shoulder.x - ankle.x)

        if body_angle < self.MIN_BODY_ANGLE_FOR_PUSHUP:
            return False, body_x_span

        if body_x_span < self.MIN_BODY_X_SPAN:
            return False, body_x_span

        return True, body_x_span

    def _reset_motion_state(self):
        self.stage = "need_pushup_pose"
        self.has_been_up = False
        self.bottom_reached = False
        self.rep_form_ok = True
        self.up_stable_frames = 0
        self.down_stable_frames = 0
        self.cooldown_frames = 0

    def reset_count(self):
        self.count = 0
        self.stage = "waiting"
        self.has_been_up = False
        self.bottom_reached = False
        self.rep_form_ok = True
        self.up_stable_frames = 0
        self.down_stable_frames = 0
        self.cooldown_frames = 0

    def predict_label(self, features):
        if self.model is None:
            return "no_model"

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
                "elbow_angle": 0,
                "body_angle": 0,
                "visibility_min": round(visibility_min, 2),
                "form_ok": False,
                "feedback": "Camera chưa thấy rõ toàn thân, hãy đặt camera xa hơn",
            }

        features = get_pushup_image_features(landmarks)

        elbow_angle = features["elbow_angle"]
        body_angle = features["body_angle"]

        label = self.predict_label(features)

        valid_pushup_pose, body_x_span = self._valid_pushup_pose(landmarks, features)

        if not valid_pushup_pose:
            self._reset_motion_state()

            return {
                "count": self.count,
                "stage": self.stage,
                "label": label,
                "elbow_angle": round(elbow_angle, 2),
                "body_angle": round(body_angle, 2),
                "visibility_min": round(visibility_min, 2),
                "form_ok": False,
                "feedback": "Chưa vào tư thế hít đất, hãy đặt người nằm ngang trong khung hình",
            }

        if self.cooldown_frames > 0:
            self.cooldown_frames -= 1

        # Nếu trong quá trình rep mà form sai thì rep này không được tính là đúng
        if label not in ["correct", "no_model"]:
            self.rep_form_ok = False

        # ==========================
        # LOGIC ĐẾM REP HÍT ĐẤT ĐÚNG
        # ==========================

        if elbow_angle > self.UP_ELBOW_THRESHOLD:
            self.up_stable_frames += 1
            self.down_stable_frames = 0

            if self.up_stable_frames >= self.STABLE_FRAME_REQUIRED:
                if (
                    self.stage == "down"
                    and self.bottom_reached
                    and self.has_been_up
                    and self.cooldown_frames == 0
                    and self.rep_form_ok
                    and label in ["correct", "no_model"]
                ):
                    self.count += 1
                    self.cooldown_frames = self.COUNT_COOLDOWN

                self.stage = "up"
                self.has_been_up = True
                self.bottom_reached = False
                self.rep_form_ok = label in ["correct", "no_model"]

        elif elbow_angle < self.DOWN_ELBOW_THRESHOLD:
            self.down_stable_frames += 1
            self.up_stable_frames = 0

            if self.down_stable_frames >= self.STABLE_FRAME_REQUIRED:
                if self.has_been_up:
                    self.stage = "down"
                    self.bottom_reached = True

        else:
            self.up_stable_frames = 0
            self.down_stable_frames = 0

            if self.stage not in ["up", "down"]:
                self.stage = "middle"

        feedback_map = {
            "correct": "Tư thế ổn, tiếp tục",
            "hip_low": "Hông bị thấp, nâng hông lên",
            "hip_high": "Hông quá cao, hạ hông xuống",
            "not_low_enough": "Bạn chưa hạ người đủ sâu",
            "no_model": "Chưa có model, chỉ đang đếm theo góc khuỷu tay",
        }

        feedback = feedback_map.get(label, f"Tư thế: {label}")

        return {
            "count": self.count,
            "stage": self.stage,
            "label": label,
            "elbow_angle": round(elbow_angle, 2),
            "body_angle": round(body_angle, 2),
            "visibility_min": round(visibility_min, 2),
            "form_ok": label in ["correct", "no_model"],
            "feedback": feedback,
        }