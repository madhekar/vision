from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SCREEN_SIZE = (1920, 1080)
PHOTO_PATH = Path("/home/madhekar/IMG_9320-1.PNG")
CAPTION = "Moment in London — Dec 2026"

img = Image.open(PHOTO_PATH).convert("RGB")
img = img.resize(SCREEN_SIZE, Image.Resampling.LANCZOS)

# Add a soft translucent bar for readable text
overlay = Image.new("RGBA", SCREEN_SIZE, (0, 0, 0, 0))
draw = ImageDraw.Draw(overlay)
bar_height = 140
draw.rectangle(
    [(0, SCREEN_SIZE[1] - bar_height), (SCREEN_SIZE[0], SCREEN_SIZE[1])],
    fill=(0, 0, 0, 150),
)

composed = Image.alpha_composite(img.convert("RGBA"), overlay)
draw = ImageDraw.Draw(composed)
font = ImageFont.load_default()
draw.text((48, SCREEN_SIZE[1] - 95), CAPTION, fill=(255, 255, 255, 255), font=font)

composed.convert("RGB").save("./frame_out.jpg")
