"""Probability on every site, for a number of times, and the row in the middle with the exact values."""
import numpy as np

from common import example, grid, rounded, write

STEP, FRAMES = 0.25, 25

program = example("square_lattice_particle")
pt, z, side, middle = program["pt"], program["z"], program["SIDE"], program["MIDDLE"]
values, largest_error = np.zeros((FRAMES, side, side)), 0.0
evolution = pt.time_evolution(program["hamiltonian"], STEP * (FRAMES - 1), time_step=STEP / 10)
for row in range(side):
    for column in range(side):
        series = pt.expectation((1 - z[row, column]) / 2, program["one_particle"], evolution).time_series(target_error=1e-3)
        values[:, row, column] = series.values[::10]
        largest_error = max(largest_error, series.estimated_errors.max())
exact = np.array([[[program["exact"](row, column, STEP * frame) for column in range(side)] for row in range(side)] for frame in range(FRAMES)])
print("largest deviation", abs(values - exact).max(), flush=True)

place = {"low": -0.5, "high": side - 0.5, "first": 0, "step": 1, "count": side, "ticks": list(range(side))}
write("square_lattice_particle", {
    "control": "Time", "labels": [f"$Jt = {STEP * frame:g}$" for frame in range(FRAMES)], "start": 3, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**place, "label": "column"}, "y": {**place, "label": "row"},
         "value": {"label": "probability", "scale": "sequential", "limit": 1, "root": True, "ticks": [0, 0.05, 0.2, 0.5, 1]}, "frames": [grid(np.clip(frame, 0, 1)) for frame in values]},
        {"kind": "curve", "x": {**place, "label": "column, in the row 3"}, "y": {"label": "probability", "low": 0, "high": 0.4, "ticks": [0, 0.1, 0.2, 0.3, 0.4]},
         "series": [{"name": "exact", "role": "exact", "x": list(range(side)), "frames": [rounded(frame[middle]) for frame in exact]},
                    {"name": "PathTube", "role": "pathtube", "x": list(range(side)), "frames": [rounded(frame[middle]) for frame in values]}]}]})
