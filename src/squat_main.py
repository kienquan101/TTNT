import cv2

from src.config import CAMERA_INDEX
from src.core.pose_estimator import PoseEstimator
from src.core.squat_analyzer import SquatAnalyzer
from src.utils.drawing import draw_pose
from src.utils.text_draw import draw_vietnamese_text
from src.utils.voice import VoiceSpeaker


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Khong mo duoc camera")
        return

    estimator = PoseEstimator()
    analyzer = SquatAnalyzer()
    speaker = VoiceSpeaker()

    last_spoken_count = 0

    print("Gym AI Coach - Squat")
    print("Nhan q de thoat")
    print("Nhan r de reset so lan squat")
    print("Nhan m de bat/tat voice")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Khong doc duoc frame")
            break

        frame = cv2.flip(frame, 1)
        result = estimator.detect(frame)

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]
            draw_pose(frame, landmarks)

            info = analyzer.analyze(landmarks)

            # ==========================
            # VOICE ĐẾM SQUAT ĐÚNG
            # ==========================
            if info["count"] > last_spoken_count:
                last_spoken_count = info["count"]

                message = f"Squat correct {info['count']}"
                print("VOICE EVENT:", message)
                speaker.say(message)

            # ==========================
            # HIỂN THỊ THÔNG TIN
            # ==========================
            cv2.putText(
                frame,
                f"So lan squat: {info['count']}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                f"Giai doan: {info['stage']}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                f"Nhan dang: {info['label']}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"Goc goi: {info['knee_angle']}",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"Goc hong: {info['hip_angle']}",
                (20, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"Goc than: {info['torso_angle']}",
                (20, 225),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            color = (0, 255, 0) if info["form_ok"] else (0, 0, 255)

            frame = draw_vietnamese_text(
                frame,
                info["feedback"],
                (20, 265),
                font_size=28,
                color=color,
            )

        else:
            frame = draw_vietnamese_text(
                frame,
                "Khong phat hien duoc nguoi",
                (20, 40),
                font_size=30,
                color=(0, 0, 255),
            )

        cv2.imshow("Gym AI Coach - Squat", frame)

        key = cv2.waitKey(1) & 0xFF

        # Bật/tắt voice
        if key == ord("m"):
            voice_on = speaker.toggle()
            print("Voice:", "ON" if voice_on else "OFF")

        # Reset số lần squat
        if key == ord("r"):
            if hasattr(analyzer, "reset_count"):
                analyzer.reset_count()

            last_spoken_count = 0
            speaker.say("Đã reset số lần squat")
            print("Reset squat count")

        # Thoát
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    estimator.close()
    speaker.stop()


if __name__ == "__main__":
    main()