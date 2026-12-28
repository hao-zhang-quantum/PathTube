"""worldlines.gif: a quantum echo on 6 x 6 qubits, layer by layer, with the current gate and the next one in boxes on the right. The colored tiles
are the 8 quantum states that are kept, the other 28 are random signs. It shows the circuit of the example "Worldlines" and uses its data.

    python make_worldlines_gif.py          needs Pillow"""
import json
from math import cos, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SOURCE = (HERE.parent / "examples" / "data" / "worldlines.js").read_text()
DATA = json.loads(SOURCE[SOURCE.index("worldlines = ") + 13:].rstrip(";\n"))
PATHS = [DATA["paths"][str(line)] for line in range(len(DATA["paths"]))]
SIDE, SPACING, HEIGHT, WIDTH, SCALE, KEPT, STEPS, LAYERS = 6, 24, 152, 204, 3, 8, 7, 10
LINES = DATA["lines"][DATA["kept"].index(KEPT)]
BACKGROUND, GRID, SIGN, OTHERS, MEASURED, FLIPPED, WHITE = COLORS = "#080a1c", "#1b1e48", "#5a5fb8", "#5fe6f0", "#ffb347", "#b9a2ff", "#ffffff"
LETTERS = {letter: rows.split() for letter, rows in {                                    # five rows of three pixels
    "A": ".#. #.# ### #.# #.#", "B": "##. #.# ##. #.# ##.", "C": ".## #.. #.. #.. .##", "D": "##. #.# #.# #.# ##.", "E": "### #.. ##. #.. ###",
    "F": "### #.. ##. #.. #..", "G": ".## #.. #.# #.# .##", "H": "#.# #.# ### #.# #.#", "I": "### .#. .#. .#. ###", "K": "#.# #.# ##. #.# #.#",
    "L": "#.. #.. #.. #.. ###",
    "M": "#.# ### ### #.# #.#", "N": "##. #.# #.# #.# #.#", "O": "### #.# #.# #.# ###", "P": "### #.# ### #.. #..", "R": "##. #.# ##. #.# #.#",
    "S": ".## #.. .#. ..# ##.", "T": "### .#. .#. .#. .#.", "U": "#.# #.# #.# #.# ###", "W": "#.# #.# ### ### #.#", "X": "#.# #.# .#. #.# #.#",
    "Y": "#.# #.# .#. .#. .#.", "Z": "### ..# .#. #.. ###", "+": "... .#. ### .#. ...", " ": "... ... ... ... ...", "0": "### #.# #.# #.# ###",
    "1": ".#. ##. .#. .#. ###", "2": "##. ..# .#. #.. ###", "3": "##. ..# .#. ..# ##.", "4": "#.# #.# ### ..# ..#", "5": "### #.. ##. ..# ##.",
    "6": ".## #.. ### #.# ###", "7": "### ..# .#. .#. .#.", "8": "### #.# ### #.# ###", "9": "### #.# ### ..# ##."}.items()}


def place(qubit):
    margin = (HEIGHT - (SIDE - 1) * SPACING) // 2
    return margin + SPACING * (qubit % SIDE), margin + SPACING * (qubit // SIDE)


def write(pen, text, x, y, color):
    """Centered at x, from y downwards."""
    x -= (4 * len(text) - 1) // 2
    for number, letter in enumerate(text):
        for row, pixels in enumerate(LETTERS[letter]):
            for column, pixel in enumerate(pixels):
                if pixel == "#":
                    pen.point([x + 4 * number + column, y + row], color)


def tile(pen, x, y, color, letter=""):
    pen.rectangle([x - 7, y - 7, x + 7, y + 7], BACKGROUND)
    pen.rectangle([x - 6, y - 6, x + 6, y + 6], color)
    write(pen, letter, x, y - 2, BACKGROUND)


def sign(line, layer):
    """Both ways the same, since the gates of the way back are the inverse ones."""
    x = sin((line * 10 + layer) * 127.1 + 311.7) * 43758.5453
    return -1 if x % 1 < 0.5 else 1


def piece(pen, y, kind, layer, part=0.0):
    """A gate in its box."""
    x = 178
    pen.rectangle([x - 23, y - 18, x + 23, y + 18], BACKGROUND, SIGN)
    if kind == "turn":
        for number, letter in enumerate("XYZ"):
            tile(pen, x + 14 * (number - 1), y, OTHERS, letter)
    elif kind == "swap":
        shift = round(8 * (1 - 2 * part))
        for side, color in ((1, SIGN), (-1, OTHERS)):
            tile(pen, *((x + side * shift, y) if layer % 2 == 0 else (x, y + side * shift)), color)
    else:
        tile(pen, x, y, *((FLIPPED, "X") if kind == "flip" else (MEASURED, "Z")))


def draw(stage, following, part=0.0):
    """The states and the gate boxes after `part` of a stage. On the way back the parts of a swap run from 1 to 0."""
    kind, layer, way = stage
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    pen = ImageDraw.Draw(image)
    for qubit in range(SIDE ** 2):
        for neighbor in ([qubit + 1] if (qubit + 1) % SIDE else []) + ([qubit + SIDE] if qubit + SIDE < SIDE ** 2 else []):
            pen.line([place(qubit), place(neighbor)], GRID)
    now = layer if kind == "turn" else LAYERS if kind == "flip" else 0
    at = []
    for path in PATHS:
        (x0, y0), (x1, y1) = (place(path[moment]) for moment in ((layer, layer + 1) if kind == "swap" else (now, now)))
        at.append((round(x0 + part * (x1 - x0)), round(y0 + part * (y1 - y0))))
    for line, (x, y) in enumerate(at):
        if line not in LINES:
            pen.rectangle([x - 4, y - 4, x + 4, y + 4], BACKGROUND)
            pen.rectangle([x - 2, y, x + 2, y], SIGN)
            if sign(line, min(layer, LAYERS - 1)) > 0:
                pen.rectangle([x, y - 2, x, y + 2], SIGN)
    for line in reversed(LINES):
        special = {DATA["order"][0]: (MEASURED, "Z" if kind == "measure" else ""), DATA["order"][1]: (FLIPPED, "X" if kind == "flip" else "")}
        color, letter = special.get(line, (OTHERS, ""))
        if letter:
            pen.rectangle([at[line][0] - 9, at[line][1] - 9, at[line][0] + 9, at[line][1] + 9], WHITE)
        tile(pen, *at[line], color, DATA["turns"][layer][PATHS[line][layer]] if kind == "turn" else letter)
    write(pen, "NOW", 178, 8, WHITE)
    piece(pen, 35, *stage[:2], part)
    write(pen, dict(turn="ROTATE", swap="SWAP+ZZ", flip="FLIP", measure="MEASURE")[kind], 178, 57, OTHERS)
    write(pen, "NEXT", 178, 74, WHITE)
    piece(pen, 101, *following[:2], 0.0 if following[2] == "FORWARD" else 1.0)
    write(pen, f"LAYER {layer + 1 if kind in ('turn', 'swap') else LAYERS if kind == 'flip' else 0}", 178, 128, WHITE)
    write(pen, way, 178, 138, SIGN)
    return image.resize((WIDTH * SCALE, HEIGHT * SCALE), Image.NEAREST)


if __name__ == "__main__":
    colors = Image.new("P", (1, 1))
    colors.putpalette([int(color[i:i + 2], 16) for color in COLORS for i in (1, 3, 5)])
    there = [(kind, layer, "FORWARD") for layer in range(LAYERS) for kind in ("turn", "swap")]
    back = [(kind, layer, "BACK") for kind, layer, _ in reversed(there)]
    stages, frames, pause = [*there, ("flip", LAYERS, "HALFWAY"), *back, ("measure", 0, "BACK")], [], []
    for number, stage in enumerate(stages):
        following = stages[(number + 1) % len(stages)]
        parts = [(1 - cos(pi * step / STEPS)) / 2 for step in range(STEPS + 1)] if stage[0] == "swap" else [0.0]
        frames += [draw(stage, following, part) for part in (parts if stage[2] == "FORWARD" else parts[::-1])]
        pause += [40] * len(parts) if stage[0] == "swap" else [280 if stage[0] == "turn" else 1100]
    frames = [frame.quantize(palette=colors, dither=Image.Dither.NONE) for frame in frames]
    frames[0].save(HERE / "worldlines.gif", save_all=True, append_images=frames[1:], duration=pause, loop=0, optimize=False)
    print(f"{len(frames)} frames, {sum(pause) / 1000:.1f} s")
