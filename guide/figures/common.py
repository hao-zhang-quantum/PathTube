"""Shared by the scripts of the figures: the functions of an example, and the file that build.py draws the figure from.

A figure has panels, and a slider with one frame for every setting: `control` is its name, `labels` has the text for every setting, and `start` is
the setting shown first. Kinds of panels:
    map      a value on a grid, from `grid(...)`, with the axes `x` and `y` = {label, first, step, count}
    device   a value on every qubit of a processor, at `positions`, joined by `bonds`
    curve    `series` of points or lines over the axes `x` and `y` = {label, low, high, ticks}. Its `role` is pathtube, exact or other
On a map, `position` has a horizontal line for every setting, `lines` a straight line {x: [from, to], y: [from, to]}.
`value` describes the colours: {label, scale: sequential or diverging, limit, root: True for square-root colours, ticks}.
Text may contain formulas between dollar signs."""
import base64
import json
import sys
from pathlib import Path

import numpy as np

GUIDE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GUIDE))

import pathtube  # noqa: E402
from source import EXAMPLES, Example, figure_fingerprint, package_fingerprint  # noqa: E402

HIDDEN = -32768
FINGERPRINTS = {}                   # of the examples when their figures were started


def example(name):
    FINGERPRINTS[name] = figure_fingerprint(name)
    return Example(EXAMPLES / f"{name}.py").namespace()


def grid(rows, limit=1.0, hidden=None):
    """Numbers between -limit and limit as 16-bit integers in base64, row after row. Cells that are `hidden` are drawn grey."""
    rows = np.array(rows, dtype=float)
    if abs(rows[~hidden] if hidden is not None else rows).max() > limit * (1 + 1e-9):
        raise ValueError(f"a number is larger than {limit}")
    numbers = np.round(np.clip(rows / limit, -1, 1) * 32767)
    return base64.b64encode((numbers if hidden is None else np.where(hidden, HIDDEN, numbers)).astype("<i2").tobytes()).decode()


def rounded(numbers):
    return [round(float(number), 6) for number in numbers]


def write(name, data):
    data = {"package": package_fingerprint(Path(pathtube.__file__).parent), "fingerprint": FINGERPRINTS[name], **data}
    (GUIDE / "results" / f"{name}.figure.json").write_text(json.dumps(data, default=float, ensure_ascii=False) + "\n", encoding="utf-8")
    print(name, "largest estimated error", data["error"], flush=True)
