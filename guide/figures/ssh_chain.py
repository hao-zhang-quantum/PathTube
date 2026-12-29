"""Probability on every site and at every time, for several strengths of the first bond, and the end of the chain with the exact curve."""
import numpy as np

from common import example, grid, rounded, write

FIRST, TIMES, INNER, REACH = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5), np.linspace(0, 20, 101), 4, 24
FINE = np.linspace(0, 20, 201)

program = example("ssh_chain")
pt, x, y, z = program["pt"], program["x"], program["y"], program["z"]
maps, points, exact, largest_error = [], [], [], 0.0
for v in FIRST:
    hamiltonian = -sum(strength / 2 * (x[i] * x[i + 1] + y[i] * y[i + 1]) for i, strength in enumerate(program["bonds"](v, 1.0)) if strength)
    evolution = pt.time_evolution(hamiltonian, TIMES[-1], time_step=TIMES[1] / INNER)
    rows = []
    for site in range(REACH):
        series = pt.expectation((1 - z[site]) / 2, program["at_the_end"], evolution).time_series(target_error=2e-3)
        rows.append(series.values[::INNER])
        largest_error = max(largest_error, series.estimated_errors.max())
    maps.append(grid(np.clip(rows, 0, 1)))
    points.append(rounded(rows[0][::2]))
    exact.append(rounded(program["exact"](v, 1.0, time) for time in FINE))
    print(v, "largest deviation", max(abs(np.array(points[-1]) - np.array(exact[-1][::4]))), largest_error, flush=True)

time = {"label": "time $wt$", "low": 0, "high": 20, "ticks": [0, 5, 10, 15, 20]}
write("ssh_chain", {
    "control": "First bond", "labels": [f"$v = {v:g}\\,w$" if v else "$v = 0$" for v in FIRST], "start": FIRST.index(0.5), "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": TIMES[1], "count": len(TIMES)},
         "y": {"label": "site", "first": 0, "step": 1, "count": REACH, "ticks": [0, 5, 10, 15, 20]},
         "value": {"label": "probability", "scale": "sequential", "limit": 1, "root": True, "ticks": [0, 0.05, 0.2, 0.5, 1]}, "frames": maps},
        {"kind": "curve", "x": time, "y": {"label": "probability at the end", "low": 0, "high": 1.02, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(TIMES[::2]), "frames": points}]}]})
