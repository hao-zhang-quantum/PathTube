"""Probability on every site and at every time, for several strengths of the disorder, and the width with the exact curve."""
import numpy as np

from common import example, grid, rounded, write

DISORDERS, TIMES, INNER = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 8.0), np.linspace(0, 15, 76), 4
FINE = np.linspace(0, 15, 151)

program = example("anderson_localization")
pt, sites, start = program["pt"], program["SITES"], program["START"]
maps, points, exact, largest_error = [], [], [], 0.0
for disorder in DISORDERS:
    potential = sum(energy * n for energy, n in zip(program["energies"](disorder), program["occupation"]))
    evolution = pt.time_evolution(program["hopping"] + potential, TIMES[-1], time_step=TIMES[1] / INNER)
    rows = []
    for site in range(sites):
        series = pt.expectation(program["occupation"][site], program["one_particle"], evolution).time_series(target_error=1e-3)
        rows.append(series.values[::INNER])
        largest_error = max(largest_error, series.estimated_errors.max())
    rows = np.array(rows)
    maps.append(grid(np.clip(rows, 0, 1)))
    points.append(rounded(np.sqrt(np.maximum(program["squared_distance"] @ rows, 0))[::3]))
    exact.append(rounded(program["exact"](disorder, time) for time in FINE))
    print(disorder, "largest deviation of the width", max(abs(np.array(points[-1]) - np.array(exact[-1][::6]))), largest_error, flush=True)

time = {"label": "time $Jt$", "low": 0, "high": 15, "ticks": [0, 3, 6, 9, 12, 15]}
write("anderson_localization", {
    "control": "Disorder", "labels": [f"$W = {disorder:g}\\,J$" if disorder else "$W = 0$" for disorder in DISORDERS], "start": DISORDERS.index(3.0),
    "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": TIMES[1], "count": len(TIMES)},
         "y": {"label": "distance from the start (sites)", "first": -start, "step": 1, "count": sites, "ticks": [-30, -20, -10, 0, 10, 20, 30]},
         "value": {"label": "probability", "scale": "sequential", "limit": 1, "root": True, "ticks": [0, 0.05, 0.2, 0.5, 1]}, "frames": maps},
        {"kind": "curve", "x": time, "y": {"label": "width (sites)", "low": 0, "high": 22, "ticks": [0, 5, 10, 15, 20]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(TIMES[::3]), "frames": points}]}]})
