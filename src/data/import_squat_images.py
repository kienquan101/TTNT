import os
from pathlib import Path

import cv2
import mysql.connector
from dotenv import load_dotenv

from src.core.pose_estimator import PoseEstimator
from src.core.squat_features import get_squat_features


load_dotenv()

DATASET_DIR = Path("dataset_images") / "squat"

LABEL_FOLDERS = {
    "correct": DATASET_DIR / "correct",
    "knee_forward": DATASET_DIR / "knee_forward",
    "back_bent": DATASET_DIR / "back_bent",
    "not_low_enough": DATASET_DIR / "not_low_enough",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", 3306)),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
    )


def save_squat_sample(label, features, image_path, person_code="P001"):
    conn = get_connection()
    cursor = conn.cursor()

    sql = """
    INSERT INTO squat_training_samples (
        person_code,
        label,
        knee_angle,
        hip_angle,
        torso_angle,
        shin_angle,
        hip_knee_y_diff,
        knee_ankle_x_diff,
        visibility_min,
        image_path,
        source_type
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'image')
    """

    values = (
        person_code,
        label,
        features["knee_angle"],
        features["hip_angle"],
        features["torso_angle"],
        features["shin_angle"],
        features["hip_knee_y_diff"],
        features["knee_ankle_x_diff"],
        features["visibility_min"],
        str(image_path),
    )

    cursor.execute(sql, values)
    conn.commit()

    cursor.close()
    conn.close()


def get_image_files(folder_path):
    if not folder_path.exists():
        return []

    image_files = []

    for file_path in folder_path.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
            image_files.append(file_path)

    return image_files


def clear_old_image_samples():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("DELETE FROM squat_training_samples WHERE source_type = 'image'")
    conn.commit()

    cursor.close()
    conn.close()


def main():
    print("Import squat images to MySQL...")
    print(f"Dataset folder: {DATASET_DIR}")

    estimator = PoseEstimator()

    clear_old_image_samples()

    total_saved = 0
    total_skipped = 0

    for label, folder_path in LABEL_FOLDERS.items():
        image_files = get_image_files(folder_path)

        print(f"\nLabel: {label}")
        print(f"Found images: {len(image_files)}")

        for image_path in image_files:
            frame = cv2.imread(str(image_path))

            if frame is None:
                print(f"[SKIP] Cannot read image: {image_path}")
                total_skipped += 1
                continue

            result = estimator.detect(frame)

            if not result.pose_landmarks:
                print(f"[SKIP] No pose detected: {image_path}")
                total_skipped += 1
                continue

            landmarks = result.pose_landmarks[0]
            features = get_squat_features(landmarks)

            if features["visibility_min"] < 0.3:
                print(f"[SKIP] Low visibility: {image_path}")
                total_skipped += 1
                continue

            save_squat_sample(label, features, image_path)
            total_saved += 1

            print(f"[SAVED] {label}: {image_path.name}")

    estimator.close()

    print("\nDone.")
    print(f"Total saved: {total_saved}")
    print(f"Total skipped: {total_skipped}")


if __name__ == "__main__":
    main()