"""Correlation of the first ion with every other one for all times, for every exponent, and the pair in panel (b) with the exact curve."""
import numpy as np

from common import example, grid, rounded, write

TIMES, FINE, OTHER = np.linspace(0, 0.8, 41), np.linspace(0, 0.8, 161), 5

program = example("trapped_ions")
pt, z, IONS = program["pt"], program["z"], program["IONS"]
maps, points, exact, largest_error = [], [], [], 0.0
for exponent in program["EXPONENTS"]:
    evolution = pt.time_evolution(program["hamiltonian"](exponent), TIMES[-1], time_step=TIMES[1])
    single = [pt.expectation(z[ion], program["start"], evolution).time_series() for ion in range(IONS)]
    double = [pt.expectation(z[0] * z[ion], program["start"], evolution).time_series() for ion in range(1, IONS)]
    rows = np.array([both.values - single[0].values * one.values for both, one in zip(double, single[1:])])
    largest_error = max(largest_error, max(series.estimated_errors.max() for series in single + double))
    maps.append(grid(rows, 0.5))
    points.append(rounded(rows[OTHER - 1]))
    exact.append(rounded(program["exact"](0, OTHER, exponent, time) for time in FINE))
    print(exponent, "largest deviation", max(abs(np.array(points[-1]) - np.array(exact[-1][::4]))), "range", rows.min(), rows.max(), flush=True)

time = {"label": "time $Jt$", "low": 0, "high": 0.8, "ticks": [0, 0.2, 0.4, 0.6, 0.8]}
write("trapped_ions", {
    "control": "Exponent", "labels": [f"$\\alpha = {exponent:.2f}$" for exponent in program["EXPONENTS"]], "start": 0, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": TIMES[1], "count": len(TIMES)},
         "y": {"label": "ion", "first": 2, "step": 1, "count": IONS - 1, "ticks": [2, 4, 6, 8, 10]},
         "value": {"label": "correlation with ion 1", "scale": "sequential", "limit": 0.5, "root": False, "ticks": [0, 0.1, 0.2, 0.3, 0.4, 0.5]}, "frames": maps},
        {"kind": "curve", "x": time, "y": {"label": "correlation of ions 1 and 6", "low": 0, "high": 0.4, "ticks": [0, 0.1, 0.2, 0.3, 0.4]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(TIMES), "frames": points}]}]})
