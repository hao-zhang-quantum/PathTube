"""Magnetization after each number of steps for every field and first angle, and the field of the experiment with the exact value."""
import numpy as np

from common import example, grid, rounded, write

FIELDS, ANGLES, AT = np.linspace(0, 4, 13), np.linspace(-np.pi / 2, np.pi / 2, 21), 2.0

program = example("digital_magnetism")
COUPLED, maps, points, exact, largest_error = program["magnetization"].__globals__, [], [], [], 0.0
for steps in (1, 2, 3):
    rows = []
    for field in FIELDS:
        COUPLED["FIELD"] = float(field)
        found = [program["magnetization"](steps, angle).compute() for angle in ANGLES]
        rows.append([result.value for result in found])
        largest_error = max(largest_error, max(result.estimated_error for result in found))
    COUPLED["FIELD"] = AT
    maps.append(grid(rows))
    points.append(rounded(rows[int(np.argmin(abs(FIELDS - AT)))]))
    exact.append(rounded(program["exact"](steps, angle) for angle in ANGLES))
    print(steps, "largest deviation", max(abs(np.array(points[-1]) - np.array(exact[-1]))), flush=True)

angle = {"label": "first angle $\\theta$", "low": -np.pi / 2, "high": np.pi / 2, "ticks": [-1.5, -1, -0.5, 0, 0.5, 1, 1.5]}
write("digital_magnetism", {
    "control": "Steps", "labels": ["1", "2", "3"], "start": 2, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**angle, "first": -np.pi / 2, "step": ANGLES[1] - ANGLES[0], "count": len(ANGLES)},
         "y": {"label": "field $h/|J|$", "first": 0, "step": FIELDS[1], "count": len(FIELDS), "ticks": [0, 1, 2, 3, 4]},
         "value": {"label": "$\\langle Z \\rangle$", "scale": "diverging", "limit": 1, "root": False, "ticks": [-1, -0.5, 0, 0.5, 1]}, "position": [AT] * 3, "frames": maps},
        {"kind": "curve", "x": angle, "y": {"label": "$\\langle Z \\rangle$ at $h = 2|J|$", "low": -0.5, "high": 1.02, "ticks": [-0.5, 0, 0.5, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(ANGLES), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(ANGLES), "frames": points}]}]})
