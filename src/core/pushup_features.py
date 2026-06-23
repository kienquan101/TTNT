from src.utils.geometry import calculate_angle, to_xy

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28


def choose_side(landmarks):
    right_visibility = (
        landmarks[RIGHT_SHOULDER].visibility +
        landmarks[RIGHT_ELBOW].visibility +
        landmarks[RIGHT_WRIST].visibility +
        landmarks[RIGHT_HIP].visibility +
        landmarks[RIGHT_KNEE].visibility +
        landmarks[RIGHT_ANKLE].visibility
    )
    left_visibility = (
        landmarks[LEFT_SHOULDER].visibility +
        landmarks[LEFT_ELBOW].visibility +
        landmarks[LEFT_WRIST].visibility +
        landmarks[LEFT_HIP].visibility +
        landmarks[LEFT_KNEE].visibility +
        landmarks[LEFT_ANKLE].visibility
    )

    if right_visibility >= left_visibility:
        return {
            "shoulder": RIGHT_SHOULDER,
            "elbow": RIGHT_ELBOW,
            "wrist": RIGHT_WRIST,
            "hip": RIGHT_HIP,
            "knee": RIGHT_KNEE,
            "ankle": RIGHT_ANKLE,
            "side": "right"
        }

    return {
        "shoulder": LEFT_SHOULDER,
        "elbow": LEFT_ELBOW,
        "wrist": LEFT_WRIST,
        "hip": LEFT_HIP,
        "knee": LEFT_KNEE,
        "ankle": LEFT_ANKLE,
        "side": "left"
    }


def get_pushup_features(landmarks):
    idx = choose_side(landmarks)

    shoulder = to_xy(landmarks[idx["shoulder"]])
    elbow = to_xy(landmarks[idx["elbow"]])
    wrist = to_xy(landmarks[idx["wrist"]])
    hip = to_xy(landmarks[idx["hip"]])
    knee = to_xy(landmarks[idx["knee"]])
    ankle = to_xy(landmarks[idx["ankle"]])

    elbow_angle = calculate_angle(shoulder, elbow, wrist)
    shoulder_angle = calculate_angle(elbow, shoulder, hip)
    hip_angle = calculate_angle(shoulder, hip, knee)
    knee_angle = calculate_angle(hip, knee, ankle)
    body_angle = calculate_angle(shoulder, hip, ankle)

    if elbow_angle > 150:
        phase = "up"
    elif elbow_angle < 95:
        phase = "down"
    else:
        phase = "middle"

    return {
        "side": idx["side"],
        "phase": phase,
        "elbow_angle": round(elbow_angle, 2),
        "shoulder_angle": round(shoulder_angle, 2),
        "hip_angle": round(hip_angle, 2),
        "knee_angle": round(knee_angle, 2),
        "body_angle": round(body_angle, 2),
    }