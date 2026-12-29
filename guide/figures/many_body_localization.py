"""Imbalance for every time and depth of the disorder, for several interactions, and its average over late times with the exact value."""
import numpy as np

from common import example, grid, rounded, write

DEPTHS, REPULSIONS, SHOWN = np.linspace(0, 8, 17), (0.0, 2.0, 4.0, 10.0), np.linspace(0, 20, 81)
LATE = np.arange(10, 20.01, 0.5)

program = example("many_body_localization")
maps, points, exact, largest_error = [], [], [], 0.0
for repulsion in REPULSIONS:
    program["exact"].__globals__["TIMES"] = LATE
    exact.append(rounded(np.mean(program["exact"](depth, repulsion)) for depth in DEPTHS))
    rows, late = [], []
    for depth in DEPTHS:
        series = program["imbalance"](depth, repulsion)
        rows.append(series.values[::10])
        late.append(np.mean([series.values[round(40 * time)] for time in LATE]))
        largest_error = max(largest_error, series.estimated_errors.max())
    maps.append(grid(rows))
    points.append(rounded(late))
    print(repulsion, "largest deviation", max(abs(np.array(points[-1]) - np.array(exact[-1]))), "error", largest_error, flush=True)

depth = {"label": "disorder $\\Delta/J$", "low": 0, "high": 8, "ticks": [0, 2, 4, 6, 8]}
write("many_body_localization", {
    "control": "Repulsion", "labels": [f"$U = {repulsion:g}\\,J$" if repulsion else "$U = 0$" for repulsion in REPULSIONS], "start": 2, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {"label": "time $Jt$", "first": 0, "step": SHOWN[1], "count": len(SHOWN), "ticks": [0, 5, 10, 15, 20]},
         "y": {**depth, "first": 0, "step": DEPTHS[1], "count": len(DEPTHS)},
         "value": {"label": "imbalance", "scale": "diverging", "limit": 1, "root": False, "ticks": [-1, -0.5, 0, 0.5, 1]}, "frames": maps},
        {"kind": "curve", "x": depth, "y": {"label": "imbalance at late times", "low": -0.1, "high": 1, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(DEPTHS), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(DEPTHS), "frames": points}]}]})
