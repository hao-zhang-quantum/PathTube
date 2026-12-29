"""Colour maps with equal steps of perceived colour (OKLab), for a light and for a dark page, and small PNG images made with them."""
import base64
import math
import struct
import zlib

STEPS = 255                                               # entry 255 is for cells without a value

# Points on the way through the map as (lightness, chroma, hue in degrees). Zero is close to the page.
SEQUENTIAL = {"light": [(1.0, 0.0, 250), (0.80, 0.09, 240), (0.60, 0.145, 250), (0.42, 0.13, 260), (0.26, 0.075, 268)],
              "dark": [(0.235, 0.012, 260), (0.42, 0.10, 262), (0.62, 0.135, 252), (0.80, 0.10, 238), (0.96, 0.035, 220)]}
NEGATIVE = {"light": [(0.975, 0.002, 250), (0.80, 0.09, 245), (0.60, 0.145, 252), (0.40, 0.125, 262)],
            "dark": [(0.27, 0.006, 260), (0.45, 0.10, 258), (0.66, 0.13, 250), (0.86, 0.085, 235)]}
POSITIVE = {"light": [(0.975, 0.002, 60), (0.82, 0.09, 70), (0.64, 0.14, 52), (0.42, 0.115, 38)],
            "dark": [(0.27, 0.006, 60), (0.45, 0.095, 45), (0.66, 0.13, 55), (0.86, 0.10, 78)]}
NO_VALUE = {"light": (205, 209, 214), "dark": (92, 98, 107)}


def lab(point):
    lightness, chroma, hue = point
    return lightness, chroma * math.cos(math.radians(hue)), chroma * math.sin(math.radians(hue))


def rgb(colour):
    lightness, a, b = colour
    l, m, s = ((lightness + x * a + y * b) ** 3 for x, y in ((0.3963377774, 0.2158037573), (-0.1055613458, -0.0638541728), (-0.0894841775, -1.291485548)))
    linear = (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
              -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s)
    return tuple(round(255 * min(1, max(0, 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055))) for v in linear)


def even(points, count):
    """`count` colours along the smooth line through the points, at equal distances."""
    points = [lab(point) for point in points]
    fine = []
    for i in range(len(points) - 1):                      # Catmull-Rom
        before, first, second, after = points[max(0, i - 1)], points[i], points[i + 1], points[min(len(points) - 1, i + 2)]
        for k in range(200):
            t = k / 200
            fine.append(tuple(0.5 * (2 * q + (r - p) * t + (2 * p - 5 * q + 4 * r - s) * t * t + (3 * q - p - 3 * r + s) * t ** 3)
                              for p, q, r, s in zip(before, first, second, after)))
    fine.append(points[-1])
    way = [0.0]
    for one, two in zip(fine, fine[1:]):
        way.append(way[-1] + math.dist(one, two))
    result, place = [], 0
    for k in range(count):
        wanted = way[-1] * k / (count - 1)
        while place < len(way) - 2 and way[place + 1] < wanted:
            place += 1
        part = (wanted - way[place]) / (way[place + 1] - way[place])
        result.append(tuple(p + part * (q - p) for p, q in zip(fine[place], fine[place + 1])))
    return result


def palette(scale, theme):
    """STEPS colours, and one for no value."""
    if scale == "sequential":
        colours = even(SEQUENTIAL[theme], STEPS)
    else:
        half = STEPS // 2 + 1
        colours = even(NEGATIVE[theme], half)[::-1] + even(POSITIVE[theme], half)[1:]
    return [rgb(colour) for colour in colours] + [NO_VALUE[theme]]


def entry(share, scale, root):
    """The colour of a value, which is given as a share of the limit, between -1 and 1."""
    if share is None:
        return STEPS
    if root:
        share = math.copysign(math.sqrt(abs(share)), share)
    if scale == "sequential":
        return round(min(1, max(0, share)) * (STEPS - 1))
    return round((min(1, max(-1, share)) + 1) / 2 * (STEPS - 1))


def png(rows, colours):
    """An image of palette entries as a data address."""
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    header = struct.pack(">IIBBBBB", len(rows[0]), len(rows), 8, 3, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"PLTE", bytes(part for colour in colours for part in colour)) + \
        chunk(b"IDAT", zlib.compress(b"".join(b"\0" + bytes(row) for row in rows), 9)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(data).decode()
