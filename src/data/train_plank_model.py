import os

import joblib
import pandas as pd
import mysql.connector
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


load_dotenv()

MODEL_PATH = os.path.join("models", "plank_posture_rf.pkl")


def get_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", 3306)),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
    )


def main():
    conn = get_connection()

    query = """
    SELECT
        label,
        body_angle,
        shoulder_angle,
        elbow_angle,
        hip_height,
        shoulder_wrist_x_diff,
        shoulder_hip_y_diff,
        visibility_min
    FROM plank_training_samples
    WHERE source_type = 'image'
    """

    df = pd.read_sql(query, conn)
    conn.close()

    df = df.dropna()

    if df.empty:
        print("Chua co du lieu anh trong bang plank_training_samples")
        print("Hay chay truoc: python -m src.data.import_plank_images")
        return

    print("So mau theo nhan:")
    print(df["label"].value_counts())

    if df["label"].nunique() < 2:
        print("Can it nhat 2 nhan khac nhau de train")
        return

    feature_cols = [
        "body_angle",
        "shoulder_angle",
        "elbow_angle",
        "hip_height",
        "shoulder_wrist_x_diff",
        "shoulder_hip_y_diff",
        "visibility_min",
    ]

    X = df[feature_cols]
    y = df["label"]

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )

    num_classes = y.nunique()
    total_samples = len(y)
    min_class_count = y.value_counts().min()

    # Nếu dữ liệu đủ, chia train/test để in report.
    # Nếu dữ liệu ít, train toàn bộ để tránh lỗi.
    if total_samples >= num_classes * 2 and min_class_count >= 2:
        test_count = max(num_classes, int(total_samples * 0.3))
        test_size = test_count / total_samples

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42,
            stratify=y,
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        print("\nClassification report:")
        print(classification_report(y_test, y_pred))

        print("\nConfusion matrix:")
        print(confusion_matrix(y_test, y_pred))
    else:
        print("\nDu lieu con it, train tren toan bo du lieu va bo qua evaluation.")
        model.fit(X, y)

    os.makedirs("models", exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "features": feature_cols,
        },
        MODEL_PATH,
    )

    print(f"\nSaved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()