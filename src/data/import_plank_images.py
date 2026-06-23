import os
from pathlib import Path

import cv2
import mysql.connector
from dotenv import load_dotenv

from src.core.pose_estimator import PoseEstimator
from src.core.plank_features import get_plank_features


load_dotenv()

DATASET_DIR = Path("dataset_images") / "plank"

LABEL_FOLDERS = {
    "correct": DATASET_DIR / "correct",
    "hip_low": DATASET_DIR / "hip_low",
    "hip_high": DATASET_DIR / "hip_high",
    "shoulder_forward": DATASET_DIR / "shoulder_forward",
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


def ensure_table():
    conn = get_connection()
    cursor = conn.cursor()

    sql = """
    CREATE TABLE IF NOT EXISTS plank_training_samples (
        id INT AUTO_INCREMENT PRIMARY KEY,
        person_code VARCHAR(50) NOT NULL DEFAULT 'P001',
        label VARCHAR(50) NOT NULL,

        body_angle FLOAT NOT NULL,
        shoulder_angle FLOAT NOT NULL,
        elbow_angle FLOAT NOT NULL,
        hip_height FLOAT NOT NULL,
        shoulder_wrist_x_diff FLOAT NOT NULL,
        shoulder_hip_y_diff FLOAT NOT NULL,
        visibility_min FLOAT NOT NULL,

        image_path VARCHAR(500),
        source_type VARCHAR(20) NOT NULL DEFAULT 'image',

        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """

    cursor.execute(sql)
    conn.commit()

    cursor.close()
    conn.close()


def clear_old_image_samples():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("DELETE FROM plank_training_samples WHERE source_type = 'image'")
    conn.commit()

    cursor.close()
    conn.close()


def save_plank_sample(label, features, image_path, person_code="P001"):
    conn = get_connection()
    cursor = conn.cursor()

    sql = """
    INSERT INTO plank_training_samples (
        person_code,
        label,
        body_angle,
        shoulder_angle,
        elbow_angle,
        hip_height,
        shoulder_wrist_x_diff,
        shoulder_hip_y_diff,
        visibility_min,
        image_path,
        source_type
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'image')
    """

    values = (
        person_code,
        label,
        features["body_angle"],
        features["shoulder_angle"],
        features["elbow_angle"],
        features["hip_height"],
        features["shoulder_wrist_x_diff"],
        features["shoulder_hip_y_diff"],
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


def main():
    print("Import plank images to MySQL...")
    print(f"Dataset folder: {DATASET_DIR.resolve()}")

    ensure_table()
    clear_old_image_samples()

    estimator = PoseEstimator()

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
                print(f"[SKIP] No pose detected: {image_path.name}")
                total_skipped += 1
                continue

            landmarks = result.pose_landmarks[0]
            features = get_plank_features(landmarks)

            if features["visibility_min"] < 0.3:
                print(f"[SKIP] Low visibility: {image_path.name}")
                total_skipped += 1
                continue

            save_plank_sample(label, features, image_path)
            total_saved += 1

            print(f"[SAVED] {label}: {image_path.name}")

    estimator.close()

    print("\nDone.")
    print(f"Total saved: {total_saved}")
    print(f"Total skipped: {total_skipped}")


if __name__ == "__main__":
    main()