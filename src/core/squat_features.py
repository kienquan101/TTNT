import math


LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28


def _point(lm):
    return (lm.x, lm.y)


def _angle(a, b, c):
    """
    Tính góc ABC, với B là điểm ở giữa.
    Ví dụ: hip-knee-ankle sẽ cho góc đầu gối.
    """
    ax, ay = _point(a)
    bx, by = _point(b)
    cx, cy = _point(c)

    v1 = (ax - bx, ay - by)
    v2 = (cx - bx, cy - by)

    dot = v1[0] * v2[0] + v1[1] * v2[1]
    len1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2)
    len2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2)

    if len1 == 0 or len2 == 0:
        return 0.0

    cos_value = dot / (len1 * len2)
    cos_value = max(-1.0, min(1.0, cos_value))

    return math.degrees(math.acos(cos_value))


def _line_angle_with_vertical(a, b):
    """
    Tính độ nghiêng của đoạn AB so với trục dọc.
    0 độ = gần như thẳng đứng.
    90 độ = gần như nằm ngang.
    """
    ax, ay = _point(a)
    bx, by = _point(b)

    dx = abs(ax - bx)
    dy = abs(ay - by)

    if dy == 0:
        return 90.0

    return math.degrees(math.atan2(dx, dy))


def _visibility(landmarks, indexes):
    total = 0.0
    for idx in indexes:
        total += getattr(landmarks[idx], "visibility", 1.0)
    return total


def choose_side(landmarks):
    """
    Chọn bên trái hoặc phải tùy bên nào MediaPipe nhìn rõ hơn.
    Squat nên quay ngang người, nên thường chỉ cần một bên cơ thể rõ là được.
    """
    left_score = _visibility(
        landmarks,
        [LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE]
    )

    right_score = _visibility(
        landmarks,
        [RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE]
    )

    if right_score > left_score:
        return {
            "shoulder": RIGHT_SHOULDER,
            "hip": RIGHT_HIP,
            "knee": RIGHT_KNEE,
            "ankle": RIGHT_ANKLE,
            "side": "right"
        }

    return {
        "shoulder": LEFT_SHOULDER,
        "hip": LEFT_HIP,
        "knee": LEFT_KNEE,
        "ankle": LEFT_ANKLE,
        "side": "left"
    }


def get_squat_features(landmarks):
    """
    Trích xuất đặc trưng cho squat:
    - knee_angle: góc đầu gối
    - hip_angle: góc hông
    - torso_angle: độ nghiêng thân người
    - shin_angle: độ nghiêng cẳng chân
    - hip_knee_y_diff: độ sâu tương đối của hông so với gối
    - knee_ankle_x_diff: độ lệch ngang giữa gối và cổ chân
    """
    side = choose_side(landmarks)

    shoulder = landmarks[side["shoulder"]]
    hip = landmarks[side["hip"]]
    knee = landmarks[side["knee"]]
    ankle = landmarks[side["ankle"]]

    knee_angle = _angle(hip, knee, ankle)
    hip_angle = _angle(shoulder, hip, knee)

    torso_angle = _line_angle_with_vertical(shoulder, hip)
    shin_angle = _line_angle_with_vertical(knee, ankle)

    hip_knee_y_diff = hip.y - knee.y
    knee_ankle_x_diff = abs(knee.x - ankle.x)

    visibility_min = min(
        getattr(shoulder, "visibility", 1.0),
        getattr(hip, "visibility", 1.0),
        getattr(knee, "visibility", 1.0),
        getattr(ankle, "visibility", 1.0),
    )

    return {
        "knee_angle": round(knee_angle, 4),
        "hip_angle": round(hip_angle, 4),
        "torso_angle": round(torso_angle, 4),
        "shin_angle": round(shin_angle, 4),
        "hip_knee_y_diff": round(hip_knee_y_diff, 4),
        "knee_ankle_x_diff": round(knee_ankle_x_diff, 4),
        "visibility_min": round(visibility_min, 4),
    }