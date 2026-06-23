import os

import joblib
import pandas as pd
import mysql.connector
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


load_dotenv()

MODEL_PATH = os.path.join("models", "squat_posture_rf.pkl")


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
        knee_angle,
        hip_angle,
        torso_angle,
        shin_angle,
        hip_knee_y_diff,
        knee_ankle_x_diff,
        visibility_min
    FROM squat_training_samples
    WHERE source_type = 'image'
    """

    df = pd.read_sql(query, conn)
    conn.close()

    df = df.dropna()

    if df.empty:
        print("Chua co du lieu anh trong bang squat_training_samples")
        print("Hay chay truoc: python -m src.data.import_squat_images")
        return

    print("So mau theo nhan:")
    print(df["label"].value_counts())

    if df["label"].nunique() < 2:
        print("Can it nhat 2 nhan khac nhau de train")
        return

    feature_cols = [
        "knee_angle",
        "hip_angle",
        "torso_angle",
        "shin_angle",
        "hip_knee_y_diff",
        "knee_ankle_x_diff",
        "visibility_min",
    ]

    X = df[feature_cols]
    y = df["label"]

    if y.value_counts().min() < 2:
        print("Moi nhan nen co it nhat 2 mau de chia train/test")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))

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