"""Probability on every site and at every time, for several forces, and the exact curve on the site where the electron started."""
import numpy as np

from common import example, grid, rounded, write

FORCES, TIMES, REACH = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0), np.linspace(0, 4 * np.pi, 97), 12
FINE, EVERY = np.linspace(0, 4 * np.pi, 241), 4

program = example("bloch_oscillations")
pt, start, maps, points, errors, exact, largest_error = program["pt"], program["START"], [], [], [], [], 0.0
unit_force = program["force"] / program["FORCE"]
for force in FORCES:
    evolution = pt.time_evolution(program["hopping"] + force * unit_force, TIMES[-1], time_step=TIMES[1] / 8)
    rows = []
    for distance in range(-REACH, REACH + 1):
        series = pt.expectation(program["occupation"][start + distance], program["one_electron"], evolution).time_series(target_error=1e-3)
        rows.append(series.values[::8])
        largest_error = max(largest_error, series.estimated_errors.max())
        if distance == 0:
            points.append(rounded(series.values[::8 * EVERY]))
            errors.append(rounded(series.estimated_errors[::8 * EVERY]))
    maps.append(grid(rows))
    program["FORCE"] = force
    exact.append(rounded(program["exact"](start, time) for time in FINE))

time = {"label": "time $Jt$", "low": 0, "high": TIMES[-1], "ticks": [0, 2, 4, 6, 8, 10, 12]}
write("bloch_oscillations", {
    "control": "Force", "labels": [f"$F = {force:g}\\,J$" for force in FORCES], "start": FORCES.index(1.0), "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": TIMES[1], "count": len(TIMES)},
         "y": {"label": "distance from the start (sites)", "first": -REACH, "step": 1, "count": 2 * REACH + 1, "ticks": [-10, -5, 0, 5, 10]},
         "value": {"label": "probability", "scale": "sequential", "limit": 1, "root": True, "ticks": [0, 0.05, 0.2, 0.5, 1]}, "frames": maps},
        {"kind": "curve", "x": time, "y": {"label": "probability at the start", "low": 0, "high": 1, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(TIMES[::EVERY]), "frames": points, "errors": errors}]}]})
