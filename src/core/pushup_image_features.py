import math


LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_ANKLE = 27
RIGHT_ANKLE = 28


def _point(lm):
    return lm.x, lm.y


def _visibility(lm):
    return getattr(lm, "visibility", 1.0)


def _angle(a, b, c):
    """
    Tính góc ABC, trong đó B là điểm ở giữa.
    Ví dụ shoulder-elbow-wrist là góc khuỷu tay.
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


def _distance_point_to_line(point, line_a, line_b):
    """
    Đo độ lệch của hông so với đường thẳng vai-cổ chân.
    Dùng để nhận biết hông thấp hoặc hông cao.
    """
    px, py = _point(point)
    ax, ay = _point(line_a)
    bx, by = _point(line_b)

    dx = bx - ax
    dy = by - ay

    if dx == 0 and dy == 0:
        return 0.0

    numerator = abs(dy * px - dx * py + bx * ay - by * ax)
    denominator = math.sqrt(dx ** 2 + dy ** 2)

    return numerator / denominator


def choose_side(landmarks):
    """
    Chọn bên trái hoặc phải tùy bên nào nhìn rõ hơn.
    Push-up nên chụp ngang, thường chỉ cần một bên rõ.
    """
    left_score = (
        _visibility(landmarks[LEFT_SHOULDER])
        + _visibility(landmarks[LEFT_ELBOW])
        + _visibility(landmarks[LEFT_WRIST])
        + _visibility(landmarks[LEFT_HIP])
        + _visibility(landmarks[LEFT_ANKLE])
    )

    right_score = (
        _visibility(landmarks[RIGHT_SHOULDER])
        + _visibility(landmarks[RIGHT_ELBOW])
        + _visibility(landmarks[RIGHT_WRIST])
        + _visibility(landmarks[RIGHT_HIP])
        + _visibility(landmarks[RIGHT_ANKLE])
    )

    if right_score > left_score:
        return {
            "shoulder": RIGHT_SHOULDER,
            "elbow": RIGHT_ELBOW,
            "wrist": RIGHT_WRIST,
            "hip": RIGHT_HIP,
            "ankle": RIGHT_ANKLE,
            "side": "right",
        }

    return {
        "shoulder": LEFT_SHOULDER,
        "elbow": LEFT_ELBOW,
        "wrist": LEFT_WRIST,
        "hip": LEFT_HIP,
        "ankle": LEFT_ANKLE,
        "side": "left",
    }


def get_pushup_image_features(landmarks):
    side = choose_side(landmarks)

    shoulder = landmarks[side["shoulder"]]
    elbow = landmarks[side["elbow"]]
    wrist = landmarks[side["wrist"]]
    hip = landmarks[side["hip"]]
    ankle = landmarks[side["ankle"]]

    elbow_angle = _angle(shoulder, elbow, wrist)

    # body_angle càng gần 180 thì thân càng thẳng
    body_angle = _angle(shoulder, hip, ankle)

    # shoulder_angle giúp nhận biết tay/thân trong động tác
    shoulder_angle = _angle(elbow, shoulder, hip)

    # hip_height là độ lệch hông khỏi đường vai-cổ chân
    hip_height = _distance_point_to_line(hip, shoulder, ankle)

    visibility_min = min(
        _visibility(shoulder),
        _visibility(elbow),
        _visibility(wrist),
        _visibility(hip),
        _visibility(ankle),
    )

    return {
        "elbow_angle": round(elbow_angle, 4),
        "body_angle": round(body_angle, 4),
        "shoulder_angle": round(shoulder_angle, 4),
        "hip_height": round(hip_height, 4),
        "visibility_min": round(visibility_min, 4),
    }