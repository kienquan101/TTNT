from src.db.db import get_connection

def create_session(user_id, exercise_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO workout_sessions (user_id, exercise_id)
        VALUES (%s, %s)
    """, (user_id, exercise_id))
    conn.commit()
    session_id = cur.lastrowid
    cur.close()
    conn.close()
    return session_id

def close_session(session_id, total_correct_reps, total_wrong_events):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        UPDATE workout_sessions
        SET ended_at = NOW(),
            total_correct_reps = %s,
            total_wrong_events = %s
        WHERE id = %s
    """, (total_correct_reps, total_wrong_events, session_id))
    conn.commit()
    cur.close()
    conn.close()

def insert_feedback(session_id, feedback_code, feedback_text, frame_time_ms):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO feedback_logs (session_id, feedback_code, feedback_text, frame_time_ms)
        VALUES (%s, %s, %s, %s)
    """, (session_id, feedback_code, feedback_text, frame_time_ms))
    conn.commit()
    cur.close()
    conn.close()

def insert_rep(session_id, rep_number, is_correct, bottom_elbow_angle, top_elbow_angle, body_angle):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO rep_logs (session_id, rep_number, is_correct, bottom_elbow_angle, top_elbow_angle, body_angle)
        VALUES (%s, %s, %s, %s, %s, %s)
    """, (session_id, rep_number, is_correct, bottom_elbow_angle, top_elbow_angle, body_angle))
    conn.commit()
    cur.close()
    conn.close()