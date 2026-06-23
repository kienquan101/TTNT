import os
from dotenv import load_dotenv

load_dotenv()

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "127.0.0.1"),
    "port": int(os.getenv("DB_PORT", 3306)),
    "database": os.getenv("DB_NAME", "gym_ai"),
    "user": os.getenv("DB_USER", "root"),
    "password": os.getenv("DB_PASSWORD", ""),
}

MODEL_PATH = os.getenv("MODEL_PATH", "models/pose_landmarker.task")
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", 0))