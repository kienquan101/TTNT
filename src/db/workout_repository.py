from src.db.db import get_connection


TABLE_NAME = "ai_workout_sessions"


def save_workout_session(
    person_code,
    exercise_name,
    target_type,
    target_value,
    result_value,
    completed,
    duration_seconds,
    correct_frames,
    wrong_frames,
    source_type="camera",
    video_name=None,
):
    conn = get_connection()
    cursor = conn.cursor()

    sql = f"""
    INSERT INTO {TABLE_NAME} (
        person_code,
        exercise_name,
        target_type,
        target_value,
        result_value,
        completed,
        duration_seconds,
        correct_frames,
        wrong_frames,
        source_type,
        video_name
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    values = (
        person_code,
        exercise_name,
        target_type,
        int(target_value),
        float(result_value),
        bool(completed),
        float(duration_seconds),
        int(correct_frames),
        int(wrong_frames),
        source_type,
        video_name,
    )

    cursor.execute(sql, values)
    conn.commit()

    cursor.close()
    conn.close()


def get_recent_sessions(limit=100):
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    sql = f"""
    SELECT
        id,
        person_code,
        exercise_name,
        target_type,
        target_value,
        result_value,
        completed,
        duration_seconds,
        correct_frames,
        wrong_frames,
        source_type,
        video_name,
        created_at
    FROM {TABLE_NAME}
    ORDER BY created_at DESC
    LIMIT %s
    """

    cursor.execute(sql, (int(limit),))
    rows = cursor.fetchall()

    cursor.close()
    conn.close()

    return rows


def get_dashboard_summary():
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    sql = f"""
    SELECT
        COUNT(*) AS total_sessions,

        SUM(
            CASE 
                WHEN completed = 1 THEN 1 
                ELSE 0 
            END
        ) AS completed_sessions,

        SUM(
            CASE 
                WHEN exercise_name = 'pushup' THEN result_value 
                ELSE 0 
            END
        ) AS total_pushup,

        SUM(
            CASE 
                WHEN exercise_name = 'squat' THEN result_value 
                ELSE 0 
            END
        ) AS total_squat,

        SUM(
            CASE 
                WHEN exercise_name = 'plank' THEN result_value 
                ELSE 0 
            END
        ) AS total_plank_seconds,

        SUM(duration_seconds) AS total_duration
    FROM {TABLE_NAME}
    """

    cursor.execute(sql)
    row = cursor.fetchone()

    cursor.close()
    conn.close()

    if row is None:
        return {
            "total_sessions": 0,
            "completed_sessions": 0,
            "total_pushup": 0,
            "total_squat": 0,
            "total_plank_seconds": 0,
            "total_duration": 0,
        }

    return row


def get_exercise_stats():
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    sql = f"""
    SELECT
        exercise_name,
        COUNT(*) AS total_sessions,
        SUM(result_value) AS total_result,
        SUM(
            CASE 
                WHEN completed = 1 THEN 1 
                ELSE 0 
            END
        ) AS completed_sessions,
        AVG(duration_seconds) AS avg_duration
    FROM {TABLE_NAME}
    GROUP BY exercise_name
    ORDER BY total_sessions DESC
    """

    cursor.execute(sql)
    rows = cursor.fetchall()

    cursor.close()
    conn.close()

    return rows