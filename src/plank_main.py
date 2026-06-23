import cv2

from src.config import CAMERA_INDEX
from src.core.pose_estimator import PoseEstimator
from src.core.plank_analyzer import PlankAnalyzer
from src.utils.drawing import draw_pose
from src.utils.text_draw import draw_vietnamese_text
from src.utils.voice import VoiceSpeaker


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Khong mo duoc camera")
        return

    estimator = PoseEstimator()
    analyzer = PlankAnalyzer()
    speaker = VoiceSpeaker()

    last_spoken_second = 0

    print("Gym AI Coach - Plank")
    print("Nhan q de thoat")
    print("Nhan r de reset thoi gian plank")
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
            # VOICE ĐẾM MỖI 5 GIÂY PLANK ĐÚNG
            # ==========================
            current_second = int(info["hold_seconds"])

            if (
                info["form_ok"]
                and current_second > 0
                and current_second % 5 == 0
                and current_second > last_spoken_second
            ):
                last_spoken_second = current_second
                speaker.say(f"Plank correct {current_second} seconds")

            # ==========================
            # HIỂN THỊ THÔNG TIN
            # ==========================
            cv2.putText(
                frame,
                f"Thoi gian dung: {info['hold_seconds']}s",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0) if info["form_ok"] else (0, 0, 255),
                2,
            )

            cv2.putText(
                frame,
                f"Giai doan: {info['stage']}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                f"Nhan: {info['label']}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"Goc than: {info['body_angle']}",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"Do lech hong: {info['hip_height']}",
                (20, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            color = (0, 255, 0) if info["form_ok"] else (0, 0, 255)

            frame = draw_vietnamese_text(
                frame,
                info["feedback"],
                (20, 230),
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

        cv2.imshow("Gym AI Coach - Plank", frame)

        key = cv2.waitKey(1) & 0xFF

        # Bật/tắt voice
        if key == ord("m"):
            voice_on = speaker.toggle()
            print("Voice:", "ON" if voice_on else "OFF")

        # Reset thời gian plank
        if key == ord("r"):
            analyzer.reset_timer()
            last_spoken_second = 0
            speaker.say("Plank timer reset")
            print("Reset plank timer")

        # Thoát
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    estimator.close()
    speaker.stop()


if __name__ == "__main__":
    main()