"""Draws the figure of an example as SVG, from results/<name>.figure.json. figures/common.py describes the file.

The page holds the frame that is shown first. What the slider changes, the images and the paths of the other frames, goes into a data file, so that
figure.js only has to exchange them. Colours that depend on the theme come from the style sheet, and every colour map exists for both themes."""
import base64
import html
import re
import struct

import colours
from mathml import LETTERS, OPERATORS, mathml, svg_text

THEMES = ("light", "dark")
HIDDEN = -32768
LOWERED = str.maketrans("0123456789ijn", "₀₁₂₃₄₅₆₇₈₉ᵢⱼₙ")


def decoded(frame, columns):
    """The rows of a grid, as shares of the limit. Hidden cells are None."""
    raw = base64.b64decode(frame)
    numbers = [None if number == HIDDEN else number / 32767 for number in struct.unpack(f"<{len(raw) // 2}h", raw)]
    return [numbers[start:start + columns] for start in range(0, len(numbers), columns)]


def plain(label):
    """A label as plain text, for screen readers and for the line that reads out a value."""
    text = re.sub(r"\\([A-Za-z]+|,)(?: (?=\w))?", lambda match: LETTERS.get(match[1]) or OPERATORS.get(match[1]) or " ", label.replace("$", ""))
    text = re.sub(r"_(\w|\{\w+\})", lambda match: match[1].strip("{}").translate(LOWERED), text)
    return re.sub(r"[{}]", "", text).replace(" ⟩", "⟩")


def number(value):
    return f"{value:g}".replace("-", "−")


class Box:
    """The area inside the axes, and the scales."""

    def __init__(self, left, top, width, height, x=(0, 1), y=(0, 1)):
        self.left, self.top, self.width, self.height, self.x_range, self.y_range = left, top, width, height, x, y

    def x(self, value):
        low, high = self.x_range
        return round(self.left + (value - low) / (high - low) * self.width, 1)

    def y(self, value):
        low, high = self.y_range
        return round(self.top + (high - value) / (high - low) * self.height, 1)


def axis_range(axis):
    """Of a map, to the edges of its first and last cell."""
    if "count" not in axis:
        return axis["low"], axis["high"]
    return axis["first"] - axis["step"] / 2, axis["first"] + (axis["count"] - 0.5) * axis["step"]


def axes(box, x, y, small):
    """The frame with ticks that point inwards, their numbers, and the labels."""
    parts = [f'<rect class="axis" x="{box.left}" y="{box.top}" width="{box.width}" height="{box.height}"/>']
    bottom, right, ticks = box.top + box.height, box.left + box.width, ""
    x_ticks, y_ticks = x["ticks"], y["ticks"]
    if small:
        x_ticks, y_ticks = (values if len(values) < 5 else values[::2 if len(values) < 8 else 3] for values in (x_ticks, y_ticks))
    for value in x_ticks:
        ticks += f"M{box.x(value)} {bottom}v-5M{box.x(value)} {box.top}v5"
        parts.append(f'<text x="{box.x(value)}" y="{bottom + (13 if small else 16)}" text-anchor="middle">{number(value)}</text>')
    for value in y_ticks:
        ticks += f"M{box.left} {box.y(value)}h5M{right} {box.y(value)}h-5"
        parts.append(f'<text x="{box.left - 6}" y="{box.y(value)}" dy="0.35em" text-anchor="end">{number(value)}</text>')
    parts.append(f'<path class="axis" d="{ticks}"/>')
    middle, short = box.top + box.height / 2, lambda label: re.split(r" from | \(", label)[0] if small else label
    parts.append(f'<text class="label" x="{box.left + box.width / 2}" y="{bottom + (27 if small else 35)}" text-anchor="middle">{svg_text(short(x["label"]))}</text>')
    place = 11 if small else 13
    parts.append(f'<text class="label" transform="translate({place} {middle}) rotate(-90)" text-anchor="middle">{svg_text(short(y["label"]))}</text>')
    return "".join(parts)


def colour_bar(box, value):
    """A bar to the right of the box, with numbers where their colours are."""
    left, width, low = box.left + box.width + 12, 11, 0 if value["scale"] == "sequential" else -1
    steps = [colours.STEPS - 1 - i for i in range(colours.STEPS)]
    parts = [images([[step] for step in steps], value["scale"], left, box.top, width, box.height, smooth=True),
             f'<rect class="axis" x="{left}" y="{box.top}" width="{width}" height="{box.height}"/>']
    for tick in value["ticks"]:
        place = colours.entry(tick / value["limit"], value["scale"], value["root"]) / (colours.STEPS - 1)
        y = round(box.top + (1 - place) * box.height, 1)
        parts.append(f'<path class="axis" d="M{left + width} {y}h-4"/><text x="{left + width + 5}" y="{y}" dy="0.35em">{number(tick)}</text>')
    parts.append(f'<text class="label" transform="translate({left + width + 45} {box.top + box.height / 2}) rotate(-90)" text-anchor="middle">'
                 f'{svg_text(value["label"])}</text>')
    return "".join(parts)


def images(rows, scale, x, y, width, height, smooth=False, extra=""):
    """The same image in the colours of both themes; the style sheet shows one of them."""
    way = "" if smooth else ' class="cells"'
    return "".join(f'<g class="{theme}-only"{extra}><image{way} href="{colours.png(rows, colours.palette(scale, theme))}" x="{x}" y="{y}" width="{width}" '
                   f'height="{height}" preserveAspectRatio="none"/></g>' for theme in THEMES)


def entries(rows, value):
    return [[colours.entry(share, value["scale"], value["root"]) for share in row] for row in rows]


def both_images(rows, value):
    return [colours.png(entries(rows, value), colours.palette(value["scale"], theme)) for theme in THEMES]


def curve_paths(box, series, frame):
    """The path of a series, and that of its error bars."""
    values = series["frames"][frame] if "frames" in series else series["values"]
    points = [(box.x(x), box.y(value)) for x, value in zip(series["x"], values) if value is not None]
    if series["role"] == "exact":
        return "M" + "L".join(f"{x} {y}" for x, y in points), ""
    if series["role"] == "pathtube":
        path = "".join(f"M{x - 3:.1f} {y - 3:.1f}h6v6h-6z" for x, y in points)
    else:
        path = "".join(f"M{x - 5:.1f} {y}a5 5 0 1 0 10 0a5 5 0 1 0 -10 0" for x, y in points)
    bars = ""
    for x, value, error in zip(series["x"], values, series["errors"][frame] if "errors" in series else []):
        if value is not None and box.y(value - error) - box.y(value + error) > 7:
            bars += f"M{box.x(x)} {box.y(value - error)}V{box.y(value + error)}"
    return path, bars


KEYS = {"pathtube": '<path class="pathtube" d="M4 -3.5h7v7h-7z"/>', "exact": '<path class="exact" d="M0 0h15"/>', "other": '<circle class="other" cx="7.5" cy="0" r="4.5"/>'}


def legend(box, series):
    """One row above the axes, which ends at their right side."""
    width = [6.1 * len(plain(entry["name"])) + 22 for entry in series]
    left, parts = box.left + box.width - sum(width) - 12 * (len(series) - 1) + 2, []
    for entry, wide in zip(series, width):
        parts.append(f'<g transform="translate({left:.0f} {box.top - 11})">{KEYS[entry["role"]]}<text x="19" dy="0.35em">{svg_text(entry["name"])}</text></g>')
        left += wide + 12
    return "".join(parts)


def draw(panel, frame, letter=None):
    """One panel. Without a letter it is the small version for the home page. Returns SVG, and what site.js needs."""
    small = letter is None
    size = (240, 150) if small else (430, 300)
    kind, value = panel["kind"], panel.get("value")
    if small:
        box = Box(42 if kind != "device" else 6, 6, 190 if kind != "device" else 228, 108 if kind != "device" else 138)
    else:
        box = Box(50 if kind != "device" else 4, 26, 300 if kind == "map" else 346 if kind == "device" else 370, 230 if kind != "device" else 262)
    title, parts, data = "" if small else f'<text class="letter" x="{0 if kind != "device" else 4}" y="15">({letter})</text>', [], {"kind": kind}

    if kind == "map":
        x, y = panel["x"], panel["y"]
        box.x_range, box.y_range = axis_range(x), axis_range(y)
        grids = [decoded(one, x["count"])[::-1] for one in panel["frames"]]
        parts.append(images(entries(grids[frame], value), value["scale"], box.left, box.top, box.width, box.height, extra=' data-image=""'))
        if "line" in panel:
            parts.append(f'<path class="guide" d="{straight(box, panel["line"])}"/>')
        if "lines" in panel:                                                  # one for every frame
            data["position"] = [straight(box, line) for line in panel["lines"]]
            parts.append(f'<path class="guide" data-position="" d="{data["position"][frame]}"/>')
        if "position" in panel:                                               # the row that the other panel shows
            lines = [f"M{box.left} {box.y(place)}h{box.width}" for place in panel["position"]]
            parts.append(f'<path class="guide" data-position="" d="{lines[frame]}"/>')
            data["position"] = lines
        parts.append(axes(box, x, y, small))
        data |= {"images": [both_images(one, value) for one in grids], "cells": panel["frames"], "limit": value["limit"], "quantity": plain(value["label"]),
                 "x": [axis_name(x), x["first"], x["step"], x["count"]], "y": [axis_name(y), y["first"], y["step"], y["count"]]}
    elif kind == "device":
        parts.append(device(box, panel, frame, small))
        columns = len(panel["positions"])
        data |= {"images": [both_images(on_the_device(panel, one), value) for one in panel["frames"]], "cells": panel["frames"], "limit": value["limit"],
                 "quantity": plain(value["label"]), "x": ["qubit", 0, 1, columns], "positions": panel["positions"]}
    else:
        x, y = panel["x"], panel["y"]
        box.x_range, box.y_range = (x["low"], x["high"]), (y["low"], y["high"])
        right, box.left = box.left + box.width, max(box.left, 30 + 6.6 * max(len(number(value)) for value in y["ticks"]) * (not small))
        box.width = right - box.left
        frames = len(next((series["frames"] for series in panel["series"] if "frames" in series), panel.get("position", [0])))
        parts.append(axes(box, x, y, small))
        if "position" in panel:
            parts.append(f'<path class="position" data-position="" d="M{box.x(panel["position"][frame])} {box.top}v{box.height}"/>')
            data["position"] = [f"M{box.x(place)} {box.top}v{box.height}" for place in panel["position"]]
        order, data["series"] = sorted(panel["series"], key=lambda series: ("other", "pathtube", "exact").index(series["role"])), []
        for series in order:
            paths = [curve_paths(box, series, one) for one in range(frames if "frames" in series else 1)]
            path, bars = paths[frame if "frames" in series else 0]
            parts.append(f'<path class="bars" data-bars="" d="{bars}"/><path class="{series["role"]}" data-path="" d="{path}"/>')
            shown = series["frames"] if "frames" in series else [series["values"]]
            data["series"].append({"name": plain(series["name"]), "main": series["role"] == "pathtube", "x": series["x"], "values": shown, "errors": series.get("errors"),
                                   "paths": [path for path, _ in paths], "bars": [bars for _, bars in paths]})
        data |= {"x": [axis_name(x)], "range": [*box.x_range]}
        if not small:
            parts.append(legend(box, panel["series"]))
    if not small and value:
        parts.append(colour_bar(box, value))
    data["box"] = [box.left / size[0], box.top / size[1], box.width / size[0], box.height / size[1]]
    if kind == "device":
        data["grid"] = device_grid(box, panel, size)
    svg = f'<svg viewBox="0 0 {size[0]} {size[1]}" role="img" aria-label="{html.escape(description(panel), quote=True)}">{title}{"".join(parts)}</svg>'
    return svg, data


def straight(box, line):
    return "M{} {}L{} {}".format(*(place for x, y in clipped(box, *zip(line["x"], line["y"])) for place in (box.x(x), box.y(y))))


def clipped(box, first, last):
    """The part of a straight line that lies inside the axes."""
    shares = [0.0, 1.0]
    for start, end, (low, high) in zip(first, last, (box.x_range, box.y_range)):
        if start != end:
            inside = sorted(((low - start) / (end - start), (high - start) / (end - start)))
            shares = [max(shares[0], inside[0]), min(shares[1], inside[1])]
    return [tuple(start + share * (end - start) for start, end in zip(first, last)) for share in shares]


def axis_name(axis):
    """What stands before a value on this axis: the symbol with an equals sign, or the words if there is no symbol."""
    symbol, unit = re.search(r"\$.+?\$", axis["label"]), re.search(r"\(\$.+?\$\)", axis["label"])
    return f"{plain(symbol[0])}{' ' + plain(unit[0]) if unit else ''} =" if symbol else re.sub(r" \(.*?\)", "", axis["label"])


def description(panel):
    if panel["kind"] == "curve":
        names = " and ".join(plain(series["name"]) for series in panel["series"])
        return f"{plain(panel['y']['label'])} against {plain(panel['x']['label'])}: {names}"
    if panel["kind"] == "device":
        return f"{plain(panel['value']['label'])} of every qubit on the processor"
    return f"Map of the {plain(panel['value']['label'])}, {plain(panel['x']['label'])} to the right and {plain(panel['y']['label'])} upwards"


def device_places(box, panel):
    """The step between neighbouring places, and the position of place (0, 0)."""
    across, down = (max(place[k] for place in panel["positions"]) for k in (0, 1))
    step = min(box.width / (across + 1), box.height / (down + 1))
    return step, box.left + (box.width - step * across) / 2, box.top + (box.height - step * down) / 2


def device_grid(box, panel, size):
    step, left, top = device_places(box, panel)
    return [left / size[0], top / size[1], step / size[0], step / size[1]]


def on_the_device(panel, frame):
    """The values as an image with one cell for every place, also for those without a qubit."""
    across, down = (max(place[k] for place in panel["positions"]) + 1 for k in (0, 1))
    rows = [[0.0] * across for _ in range(down)]
    for (column, row), share in zip(panel["positions"], decoded(frame, len(panel["positions"]))[0]):
        rows[row][column] = share
    return rows


def device(box, panel, frame, small):
    """Qubits as circles, with their bonds. The circles are cut out of an image that has one cell for every place."""
    step, left, top = device_places(box, panel)
    place = lambda qubit: (round(left + step * panel["positions"][qubit][0], 1), round(top + step * panel["positions"][qubit][1], 1))
    radius, name = round(0.36 * step, 1), f"qubits-{len(panel['positions'])}{'-small' if small else ''}"
    bonds = "".join("M{} {}L{} {}".format(*place(i), *place(j)) for i, j in panel["bonds"])
    circles = "".join('<circle cx="{}" cy="{}" r="{}"/>'.format(*place(qubit), radius) for qubit in range(len(panel["positions"])))
    rows = on_the_device(panel, panel["frames"][frame])
    picture = images(entries(rows, panel["value"]), panel["value"]["scale"], round(left - step / 2, 1), round(top - step / 2, 1),
                     round(step * len(rows[0]), 1), round(step * len(rows), 1), extra=' data-image=""')
    x, y = place(panel["marked"])
    return (f'<path class="bond" d="{bonds}"/><clipPath id="{name}">{circles}</clipPath><g clip-path="url(#{name})">{picture}</g>'
            f'<g class="outline">{circles}</g><circle class="marked" cx="{x}" cy="{y}" r="{radius + 2.5}"/>')


def figure(data):
    """The panels of a figure as SVG, and the content of its data file."""
    drawn = [draw(panel, data["start"], "abc"[number]) for number, panel in enumerate(data["panels"])]
    panels = [svg for svg, _ in drawn]
    return panels, {"start": data["start"], "labels": [mathml(label.strip("$")) if "$" in label else html.escape(label) for label in data["labels"]], "spoken": [plain(label) for label in data["labels"]],
                    "panels": [content for _, content in drawn]}


def thumbnail(data):
    return draw(data["panels"][0], data["start"])[0]
