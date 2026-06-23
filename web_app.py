import tempfile
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from src.config import CAMERA_INDEX
from src.core.pose_estimator import PoseEstimator
from src.core.pushup_analyzer import PushUpAnalyzer
from src.core.squat_analyzer import SquatAnalyzer
from src.core.plank_analyzer import PlankAnalyzer
from src.utils.drawing import draw_pose
from src.utils.text_draw import draw_vietnamese_text
from src.utils.voice import VoiceSpeaker

from src.db.workout_repository import (
    save_workout_session,
    get_recent_sessions,
    get_dashboard_summary,
    get_exercise_stats,
)


CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
PROCESS_WIDTH = 960
DISPLAY_EVERY_N_FRAMES = 2
VIDEO_DISPLAY_EVERY_N_FRAMES = 5
BLACK_FRAME_THRESHOLD = 3.0


# =========================================================
# COMMON FUNCTIONS
# =========================================================

def resize_frame_max_width(frame, max_width):
    height, width = frame.shape[:2]

    if width <= max_width:
        return frame

    scale = max_width / width
    new_size = (max_width, int(height * scale))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def is_black_frame(frame):
    if frame is None or frame.size == 0:
        return True

    return float(frame.mean()) < BLACK_FRAME_THRESHOLD


def safe_set_camera_property(cap, prop, value):
    try:
        cap.set(prop, value)
    except cv2.error:
        pass


def configure_camera(cap):
    safe_set_camera_property(cap, cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    safe_set_camera_property(cap, cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    safe_set_camera_property(cap, cv2.CAP_PROP_FPS, CAMERA_FPS)
    safe_set_camera_property(cap, cv2.CAP_PROP_BUFFERSIZE, 1)


def read_camera_warmup_frame(cap, attempts=10):
    last_frame = None

    for _ in range(attempts):
        ret, frame = cap.read()

        if ret and frame is not None:
            last_frame = frame

            if not is_black_frame(frame):
                return True, frame

        time.sleep(0.05)

    return last_frame is not None, last_frame


def open_camera():
    camera_indexes = []

    for index in [CAMERA_INDEX, 0, 1, 2]:
        if index not in camera_indexes:
            camera_indexes.append(index)

    backends = [
        cv2.CAP_DSHOW,
        cv2.CAP_MSMF,
        cv2.CAP_ANY,
    ]

    fallback_cap = None

    for index in camera_indexes:
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)

            if not cap.isOpened():
                cap.release()
                continue

            configure_camera(cap)
            has_frame, frame = read_camera_warmup_frame(cap)

            if has_frame and not is_black_frame(frame):
                return cap

            if fallback_cap is None and has_frame:
                fallback_cap = cap
            else:
                cap.release()

    if fallback_cap is not None:
        return fallback_cap

    return cv2.VideoCapture(CAMERA_INDEX)


def show_frame(frame_placeholder, frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    try:
        frame_placeholder.image(
            frame_rgb,
            channels="RGB",
            use_container_width=True,
        )
    except TypeError:
        frame_placeholder.image(
            frame_rgb,
            channels="RGB",
            use_column_width=True,
        )

def create_analyzer(exercise):
    if exercise == "pushup":
        return PushUpAnalyzer()

    if exercise == "squat":
        return SquatAnalyzer()

    return PlankAnalyzer()


def get_target_type(exercise):
    if exercise == "plank":
        return "seconds"

    return "reps"


def get_result_value(exercise, info):
    if info is None:
        return 0.0

    if exercise == "plank":
        return float(info.get("hold_seconds", 0))

    return float(info.get("count", 0))


def get_exercise_title(exercise):
    titles = {
        "pushup": "Push-up",
        "squat": "Squat",
        "plank": "Plank",
    }

    return titles.get(exercise, exercise)


def get_voice_message(exercise, value):
    if exercise == "pushup":
        return f"Push up correct {int(value)}"

    if exercise == "squat":
        return f"Squat correct {int(value)}"

    return f"Plank correct {int(value)} seconds"


def draw_completed(frame):
    return draw_vietnamese_text(
        frame,
        "HOAN THANH MUC TIEU!",
        (20, 360),
        font_size=36,
        color=(0, 255, 0),
    )


def draw_no_person(frame):
    return draw_vietnamese_text(
        frame,
        "Khong phat hien duoc nguoi",
        (20, 40),
        font_size=30,
        color=(0, 0, 255),
    )


def draw_info(frame, exercise, info, target_value):
    title = get_exercise_title(exercise)

    cv2.putText(
        frame,
        title,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    result_value = get_result_value(exercise, info)

    if exercise == "plank":
        main_text = f"Correct time: {result_value:.1f}/{target_value}s"
    else:
        main_text = f"Count: {int(result_value)}/{target_value}"

    cv2.putText(
        frame,
        main_text,
        (20, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 0),
        2,
    )

    cv2.putText(
        frame,
        f"Stage: {info.get('stage', '')}",
        (20, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2,
    )

    cv2.putText(
        frame,
        f"Label: {info.get('label', '')}",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    y = 195

    if exercise == "pushup":
        cv2.putText(
            frame,
            f"Elbow angle: {info.get('elbow_angle', 0)}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        y += 35

        cv2.putText(
            frame,
            f"Body angle: {info.get('body_angle', 0)}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

    elif exercise == "squat":
        cv2.putText(
            frame,
            f"Knee angle: {info.get('knee_angle', 0)}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        y += 35

        cv2.putText(
            frame,
            f"Hip angle: {info.get('hip_angle', 0)}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        y += 35

        cv2.putText(
            frame,
            f"Torso angle: {info.get('torso_angle', 0)}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

    else:
        cv2.putText(
            frame,
            f"Body angle: {info.get('body_angle', 0)}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        y += 35

        cv2.putText(
            frame,
            f"Hip height: {info.get('hip_height', 0)}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

    color = (0, 255, 0) if info.get("form_ok", False) else (0, 0, 255)

    frame = draw_vietnamese_text(
        frame,
        info.get("feedback", ""),
        (20, 320),
        font_size=28,
        color=color,
    )

    return frame


def analyze_frame(frame, estimator, analyzer, exercise, target_value):
    result = estimator.detect(frame)

    if not result.pose_landmarks:
        frame = draw_no_person(frame)
        return frame, None, False

    landmarks = result.pose_landmarks[0]
    draw_pose(frame, landmarks)

    info = analyzer.analyze(landmarks)

    frame = draw_info(frame, exercise, info, target_value)

    result_value = get_result_value(exercise, info)
    completed = result_value >= float(target_value)

    if completed:
        frame = draw_completed(frame)

    return frame, info, completed


# =========================================================
# REALTIME CAMERA
# =========================================================

def realtime_camera_page(person_code, exercise, target_value):
    st.subheader("Camera realtime")

    frame_placeholder = st.empty()
    status_placeholder = st.empty()

    start_clicked = st.button("Bắt đầu camera", type="primary")

    if not start_clicked:
        status_placeholder.info("Bấm Bắt đầu camera để chạy.")
        return

    st.warning(
        "Khi camera đang chạy, app sẽ tự dừng khi hoàn thành mục tiêu. "
        "Nếu muốn dừng giữa chừng, bấm Ctrl + C trong terminal."
    )

    cap = open_camera()

    if not cap.isOpened():
        status_placeholder.error("Không mở được camera.")
        return

    estimator = PoseEstimator()
    analyzer = create_analyzer(exercise)
    speaker = VoiceSpeaker()

    status_placeholder.success("Camera đang chạy...")

    start_time = time.time()

    correct_frames = 0
    wrong_frames = 0
    completed = False
    final_result = 0.0

    last_spoken_count = 0
    last_spoken_plank_second = 0
    completion_spoken = False
    frame_index = 0
    black_frames = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            status_placeholder.error("Không đọc được frame từ camera.")
            break

        if is_black_frame(frame):
            black_frames += 1

            if black_frames >= 20:
                status_placeholder.error(
                    "Camera dang tra ve khung hinh den. "
                    "Hay tat app khac dang dung camera, cap quyen camera, "
                    "hoac doi CAMERA_INDEX trong file .env sang 1 roi chay lai."
                )
                break

            time.sleep(0.05)
            continue

        black_frames = 0

        frame_index += 1
        frame = cv2.flip(frame, 1)
        frame = resize_frame_max_width(frame, PROCESS_WIDTH)

        frame, info, completed = analyze_frame(
            frame=frame,
            estimator=estimator,
            analyzer=analyzer,
            exercise=exercise,
            target_value=target_value,
        )

        if info is not None:
            final_result = get_result_value(exercise, info)

            if info.get("form_ok", False):
                correct_frames += 1
            else:
                wrong_frames += 1

            # ==========================
            # VOICE CHO HÍT ĐẤT + SQUAT
            # ==========================
            if exercise in ["pushup", "squat"]:
                current_count = int(final_result)

                if current_count > last_spoken_count:
                    last_spoken_count = current_count

                    message = get_voice_message(exercise, current_count)
                    print("VOICE EVENT:", message)
                    speaker.say(message)

            # ==========================
            # VOICE CHO PLANK MỖI 5 GIÂY
            # ==========================
            elif exercise == "plank":
                current_second = int(final_result)

                if (
                    info.get("form_ok", False)
                    and current_second > 0
                    and current_second % 5 == 0
                    and current_second > last_spoken_plank_second
                ):
                    last_spoken_plank_second = current_second

                    message = get_voice_message(exercise, current_second)
                    print("VOICE EVENT:", message)
                    speaker.say(message)

        else:
            wrong_frames += 1

        if frame_index % DISPLAY_EVERY_N_FRAMES == 0 or completed:
            show_frame(frame_placeholder, frame)

        if completed:
            if not completion_spoken:
                completion_spoken = True
                print("VOICE EVENT: Workout completed")
                speaker.say("Workout completed")

            break

    duration_seconds = time.time() - start_time

    cap.release()
    estimator.close()
    speaker.stop()

    save_workout_session(
        person_code=person_code,
        exercise_name=exercise,
        target_type=get_target_type(exercise),
        target_value=int(target_value),
        result_value=float(final_result),
        completed=completed,
        duration_seconds=duration_seconds,
        correct_frames=correct_frames,
        wrong_frames=wrong_frames,
        source_type="camera",
        video_name=None,
    )

    if completed:
        status_placeholder.success("Hoàn thành mục tiêu và đã lưu lịch sử vào MySQL.")
    else:
        status_placeholder.info("Đã dừng và lưu lịch sử vào MySQL.")


# =========================================================
# UPLOAD VIDEO
# =========================================================

def upload_video_page(person_code, exercise, target_value):
    st.subheader("Upload video để phân tích")

    uploaded_file = st.file_uploader(
        "Chọn video",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if uploaded_file is None:
        st.info("Hãy chọn video để bắt đầu phân tích.")
        return

    analyze_button = st.button("Phân tích video", type="primary")

    if not analyze_button:
        return

    temp_dir = Path(tempfile.gettempdir())
    temp_video_path = temp_dir / uploaded_file.name

    with open(temp_video_path, "wb") as f:
        f.write(uploaded_file.read())

    cap = cv2.VideoCapture(str(temp_video_path))

    if not cap.isOpened():
        st.error("Không mở được video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    estimator = PoseEstimator()
    analyzer = create_analyzer(exercise)
    speaker = VoiceSpeaker()

    frame_placeholder = st.empty()
    progress_bar = st.progress(0)
    status_placeholder = st.empty()

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_time = time.time()

    frame_index = 0
    correct_frames = 0
    wrong_frames = 0
    completed = False
    final_result = 0.0

    video_plank_seconds = 0.0
    last_spoken_count = 0
    last_spoken_plank_second = 0

    status_placeholder.info("Đang phân tích video...")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame_index += 1
        frame = resize_frame_max_width(frame, PROCESS_WIDTH)

        result = estimator.detect(frame)

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]
            draw_pose(frame, landmarks)

            info = analyzer.analyze(landmarks)

            # Với plank video, tính thời gian đúng theo FPS video
            if exercise == "plank":
                if info.get("form_ok", False):
                    video_plank_seconds += 1.0 / fps

                info["hold_seconds"] = round(video_plank_seconds, 1)

            final_result = get_result_value(exercise, info)

            if info.get("form_ok", False):
                correct_frames += 1
            else:
                wrong_frames += 1

            frame = draw_info(frame, exercise, info, target_value)

            # Voice khi phân tích video
            if exercise in ["pushup", "squat"]:
                current_count = int(final_result)

                if current_count > last_spoken_count:
                    last_spoken_count = current_count

                    message = get_voice_message(exercise, current_count)
                    print("VOICE EVENT:", message)
                    speaker.say(message)

            elif exercise == "plank":
                current_second = int(final_result)

                if (
                    info.get("form_ok", False)
                    and current_second > 0
                    and current_second % 5 == 0
                    and current_second > last_spoken_plank_second
                ):
                    last_spoken_plank_second = current_second

                    message = get_voice_message(exercise, current_second)
                    print("VOICE EVENT:", message)
                    speaker.say(message)

            if final_result >= float(target_value):
                completed = True
                frame = draw_completed(frame)

        else:
            wrong_frames += 1
            frame = draw_no_person(frame)

        if total_frames > 0:
            progress = min(frame_index / total_frames, 1.0)
            progress_bar.progress(progress)

        if frame_index % VIDEO_DISPLAY_EVERY_N_FRAMES == 0 or completed:
            show_frame(frame_placeholder, frame)

        if completed:
            print("VOICE EVENT: Workout completed")
            speaker.say("Workout completed")
            break

    duration_seconds = time.time() - start_time

    cap.release()
    estimator.close()
    speaker.stop()

    save_workout_session(
        person_code=person_code,
        exercise_name=exercise,
        target_type=get_target_type(exercise),
        target_value=int(target_value),
        result_value=float(final_result),
        completed=completed,
        duration_seconds=duration_seconds,
        correct_frames=correct_frames,
        wrong_frames=wrong_frames,
        source_type="video",
        video_name=uploaded_file.name,
    )

    progress_bar.progress(1.0)

    st.success("Đã phân tích xong video và lưu lịch sử vào MySQL.")

    st.write("### Kết quả video")

    if exercise == "plank":
        st.write(f"**Thời gian plank đúng:** {final_result:.1f} giây")
    else:
        st.write(f"**Số lần đếm được:** {int(final_result)} lần")

    st.write(f"**Hoàn thành mục tiêu:** {'Có' if completed else 'Không'}")
    st.write(f"**Frame đúng:** {correct_frames}")
    st.write(f"**Frame sai:** {wrong_frames}")
    st.write(f"**Thời gian xử lý:** {duration_seconds:.1f} giây")


# =========================================================
# DASHBOARD
# =========================================================

def dashboard_page():
    st.subheader("Dashboard thống kê")

    try:
        summary = get_dashboard_summary()
    except Exception as e:
        st.error(f"Lỗi đọc dashboard từ MySQL: {e}")
        return

    total_sessions = summary.get("total_sessions") or 0
    completed_sessions = summary.get("completed_sessions") or 0
    total_pushup = summary.get("total_pushup") or 0
    total_squat = summary.get("total_squat") or 0
    total_plank_seconds = summary.get("total_plank_seconds") or 0
    total_duration = summary.get("total_duration") or 0

    col1, col2, col3 = st.columns(3)

    col1.metric("Tổng buổi tập", int(total_sessions))
    col2.metric("Buổi hoàn thành", int(completed_sessions))
    col3.metric("Tổng thời gian xử lý", f"{float(total_duration):.1f}s")

    col4, col5, col6 = st.columns(3)

    col4.metric("Tổng hít đất", f"{int(total_pushup)} lần")
    col5.metric("Tổng squat", f"{int(total_squat)} lần")
    col6.metric("Tổng plank đúng", f"{float(total_plank_seconds):.1f}s")

    st.write("---")

    st.write("### Thống kê theo bài tập")

    try:
        exercise_stats = get_exercise_stats()
    except Exception as e:
        st.error(f"Lỗi đọc thống kê bài tập: {e}")
        return

    if exercise_stats:
        df_stats = pd.DataFrame(exercise_stats)
        st.dataframe(df_stats, use_container_width=True)

        chart_df = df_stats.set_index("exercise_name")[["total_sessions"]]
        st.bar_chart(chart_df)
    else:
        st.info("Chưa có dữ liệu thống kê.")

    st.write("---")

    st.write("### Lịch sử buổi tập gần đây")

    try:
        sessions = get_recent_sessions(limit=100)
    except Exception as e:
        st.error(f"Lỗi đọc lịch sử buổi tập: {e}")
        return

    if sessions:
        df_sessions = pd.DataFrame(sessions)
        st.dataframe(df_sessions, use_container_width=True)
    else:
        st.info("Chưa có lịch sử buổi tập.")


# =========================================================
# MAIN APP
# =========================================================

def main():
    st.set_page_config(
        page_title="AI Fitness Coach",
        page_icon="🏋️",
        layout="wide",
    )

    st.title("🏋️ AI Fitness Coach")
    st.write("Hệ thống nhận diện động tác tập luyện bằng AI")

    with st.sidebar:
        st.header("Cài đặt")

        person_code = st.text_input(
            "Mã người tập",
            value="P001",
        )

        exercise_label = st.selectbox(
            "Chọn bài tập",
            ["Hít đất", "Squat", "Plank"],
        )

        if exercise_label == "Hít đất":
            exercise = "pushup"
            target_value = st.number_input(
                "Mục tiêu số lần hít đất",
                min_value=1,
                max_value=200,
                value=10,
                step=1,
            )

        elif exercise_label == "Squat":
            exercise = "squat"
            target_value = st.number_input(
                "Mục tiêu số lần squat",
                min_value=1,
                max_value=200,
                value=10,
                step=1,
            )

        else:
            exercise = "plank"
            target_value = st.number_input(
                "Mục tiêu thời gian plank",
                min_value=5,
                max_value=600,
                value=30,
                step=5,
            )

        st.info(
            """
            Hướng dẫn:
            - Chọn người tập.
            - Chọn bài tập.
            - Nhập mục tiêu.
            - Chọn tab Camera hoặc Upload video.
            - Kết quả sẽ được lưu vào MySQL.
            - Voice sẽ phát trên máy đang chạy Python.
            """
        )

        if st.button("Test voice"):
            test_speaker = VoiceSpeaker()
            test_speaker.say("Voice is working")
            test_speaker.stop()

    tab_camera, tab_video, tab_dashboard = st.tabs(
        [
            "Camera realtime",
            "Upload video",
            "Dashboard thống kê",
        ]
    )

    with tab_camera:
        realtime_camera_page(
            person_code=person_code,
            exercise=exercise,
            target_value=int(target_value),
        )

    with tab_video:
        upload_video_page(
            person_code=person_code,
            exercise=exercise,
            target_value=int(target_value),
        )

    with tab_dashboard:
        dashboard_page()


if __name__ == "__main__":
    main()
