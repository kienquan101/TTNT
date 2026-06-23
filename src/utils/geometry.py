import math

def to_xy(landmark):
    return (landmark.x, landmark.y)

def calculate_angle(a, b, c):
    """
    Tính góc ABC (độ) từ 3 điểm 2D.
    a, b, c là tuple (x, y)
    """
    ang = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0]) -
        math.atan2(a[1] - b[1], a[0] - b[0])
    )
    ang = abs(ang)
    if ang > 180:
        ang = 360 - ang
    return ang