"""Probability of a flip on every site and at every time, for several anisotropies, and the probability of neighbours with the exact curve."""
import numpy as np

from common import example, grid, rounded, write

ANISOTROPIES, TIMES, INNER, REACH = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0), np.linspace(0, 15, 76), 4, 16
FINE = np.linspace(0, 15, 61)

program = example("two_magnons")
pt, z, first = program["pt"], program["z"], program["FIRST"]
neighbours = sum((1 - z[i]) * (1 - z[j]) for i, j in program["bonds"]) / 4
maps, points, exact, largest_error = [], [], [], 0.0
for anisotropy in ANISOTROPIES:
    evolution = pt.time_evolution(program["hamiltonian"](anisotropy), TIMES[-1], time_step=TIMES[1] / INNER)
    rows = []
    for spin in range(first - REACH, first + REACH + 2):
        series = pt.expectation((1 - z[spin]) / 2, program["two_flipped"], evolution).time_series(target_error=2e-3)
        rows.append(series.values[::INNER])
        largest_error = max(largest_error, series.estimated_errors.max())
    maps.append(grid(np.clip(rows, 0, 1)))
    series = pt.expectation(neighbours, program["two_flipped"], evolution).time_series(target_error=2e-3)
    largest_error = max(largest_error, series.estimated_errors.max())
    points.append(rounded(series.values[::3 * INNER]))
    exact.append(rounded(program["exact"](anisotropy, time) for time in FINE))
    reference = np.array([program["exact"](anisotropy, time) for time in TIMES[::3]])
    print(anisotropy, "largest deviation", max(abs(np.array(points[-1]) - reference)), largest_error, flush=True)

time = {"label": "time $Jt$", "low": 0, "high": 15, "ticks": [0, 3, 6, 9, 12, 15]}
write("two_magnons", {
    "control": "Anisotropy", "labels": [f"$\\Delta = {anisotropy:g}$" for anisotropy in ANISOTROPIES], "start": ANISOTROPIES.index(1.0), "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": TIMES[1], "count": len(TIMES)},
         "y": {"label": "distance from the start (sites)", "first": -REACH, "step": 1, "count": 2 * REACH + 2, "ticks": [-15, -10, -5, 0, 5, 10, 15]},
         "value": {"label": "probability of a flip", "scale": "sequential", "limit": 1, "root": True, "ticks": [0, 0.05, 0.2, 0.5, 1]}, "frames": maps},
        {"kind": "curve", "x": time, "y": {"label": "probability of neighbours", "low": 0, "high": 1.02, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(TIMES[::3]), "frames": points}]}]})
