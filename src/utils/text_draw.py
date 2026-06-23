from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2

def draw_vietnamese_text(frame, text, position, font_size=32, color=(0, 255, 0)):
    """
    frame: ảnh OpenCV (BGR)
    text: chuỗi tiếng Việt
    position: (x, y)
    color: màu theo BGR
    """
    # Chuyển BGR -> RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    # Font Windows có hỗ trợ tiếng Việt
    font_path = "C:/Windows/Fonts/arial.ttf"
    font = ImageFont.truetype(font_path, font_size)

    # PIL dùng RGB, nên đảo màu từ BGR -> RGB
    rgb_color = (color[2], color[1], color[0])

    draw.text(position, text, font=font, fill=rgb_color)

    # Chuyển lại RGB -> BGR
    frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return frame