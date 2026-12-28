"""button_*.png: the three buttons at the top of the README.

    python make_buttons.py          needs Pillow"""
from PIL import Image, ImageDraw

from make_worldlines_gif import BACKGROUND, FLIPPED, GRID, HERE, MEASURED, OTHERS, WHITE, write

WIDTH, HEIGHT, SCALE = 74, 17, 8


def button(name, text, color):
    small = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    pen = ImageDraw.Draw(small)
    pen.rectangle([0, 0, WIDTH - 1, HEIGHT - 1], None, color)
    pen.rectangle([1, 1, WIDTH - 2, HEIGHT - 2], None, GRID)
    for corner in ((0, 0), (WIDTH - 1, 0), (0, HEIGHT - 1), (WIDTH - 1, HEIGHT - 1)):
        pen.point(corner, BACKGROUND)
    left = (WIDTH - 4 * len(text) - 10) // 2
    pen.polygon([(left, 5), (left, 11), (left + 3, 8)], color)
    write(pen, text, left + 10 + 2 * len(text), 6, WHITE)
    small.resize((WIDTH * SCALE, HEIGHT * SCALE), Image.NEAREST).quantize(8).save(HERE / f"button_{name}.png", optimize=True)


if __name__ == "__main__":
    button("home", "HOME PAGE", OTHERS)
    button("tutorial", "TUTORIAL", MEASURED)
    button("examples", "EXAMPLES", FLIPPED)
