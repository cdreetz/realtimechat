"""Synthetic dated desktop used by the single-model Voice Lab checks."""
import base64
import io
import os

from PIL import Image, ImageDraw, ImageFont

BASE = "http://127.0.0.1:" + str(int(os.getenv("RT_LAB_PORT", "8123")))


def desktop(day):
    image = Image.new("RGB", (1440, 900), "#275480")
    draw = ImageDraw.Draw(image)

    def font(size):
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default(size=size)

    draw.rectangle((0, 0, 1440, 42), fill="#e2eaf4")
    draw.text((30, 8), "Finder     File     Edit     View     Go     Window     Help",
              font=font(20), fill="#1a2841")
    draw.rounded_rectangle((926, 619, 1106, 745), radius=9, fill="white")
    draw.rectangle((936, 630, 1096, 734), fill="#8ac8f0")
    draw.polygon(((936, 734), (1001, 655), (1054, 734)), fill="#348962")
    draw.ellipse((1045, 643, 1075, 673), fill="#ffdc72")
    label = f"Screenshot 2026-12-{day:02d}.png"
    draw.text((1016, 803), label, font=font(48), fill="white", anchor="mm")
    data = io.BytesIO()
    image.save(data, "JPEG", quality=94)
    assert len(data.getvalue()) <= 360 * 1024
    return base64.b64encode(data.getvalue()).decode("ascii")
