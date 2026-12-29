"""Correlations at every distance during ramps of several durations, and the kinks at the end against the duration with the exact curve."""
import numpy as np

from common import example, grid, rounded, write

DURATIONS, COLUMNS, REACH, LIMIT = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0), 41, 8, 0.01
FINE = np.linspace(0.5, 11, 43)

program = example("kibble_zurek")
pt, z, middle, spins = program["pt"], program["z"], program["MIDDLE"], program["SPINS"]
state = program["qubits"].product_state([[1, 1]] * spins)
maps, points, errors, largest_error = [], [], [], 0.0
for duration in DURATIONS:
    steps = (COLUMNS - 1) * int(np.ceil(duration / 0.05 / (COLUMNS - 1)))
    ramp = pt.time_evolution(lambda t: (1 - t / duration) * program["field"] + t / duration * program["coupling"], duration, time_step=duration / steps)
    rows, row_errors = [], []
    for distance in range(1, REACH + 1):
        first = middle - distance // 2
        series = pt.expectation(z[first] * z[first + distance], state, ramp).time_series(target_error=0.01)
        rows.append(series.values[::steps // (COLUMNS - 1)])
        row_errors.append(series.estimated_errors[::steps // (COLUMNS - 1)])
    hidden = np.array(row_errors) > LIMIT
    largest_error = max(largest_error, np.array(row_errors)[~hidden].max())
    maps.append(grid(rows, 1.0, hidden))
    points.append((1 - rows[0][-1]) / 2)
    errors.append(row_errors[0][-1] / 2)
    print(duration, "hidden", hidden.sum(), points[-1], errors[-1], program["exact"](duration), flush=True)

write("kibble_zurek", {
    "control": "Duration", "labels": [f"$T = {duration:g}$" for duration in DURATIONS], "start": DURATIONS.index(6.0), "error": largest_error,
    "panels": [
        {"kind": "map", "x": {"label": "time $t/T$", "first": 0, "step": 1 / (COLUMNS - 1), "count": COLUMNS, "ticks": [0, 0.25, 0.5, 0.75, 1]},
         "y": {"label": "distance $d$ (sites)", "first": 1, "step": 1, "count": REACH, "ticks": list(range(1, REACH + 1))},
         "value": {"label": "$\\langle Z_i Z_{i+d} \\rangle$", "scale": "sequential", "limit": 1, "root": False, "ticks": [0, 0.25, 0.5, 0.75, 1]}, "frames": maps},
        {"kind": "curve", "x": {"label": "duration $T$", "low": 0, "high": 11, "ticks": [0, 2, 4, 6, 8, 10]},
         "y": {"label": "kinks per bond", "low": 0, "high": 0.5, "ticks": [0, 0.1, 0.2, 0.3, 0.4, 0.5]}, "position": list(DURATIONS),
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "values": rounded(program["exact"](duration) for duration in FINE)},
                    {"name": "1/(π√T)", "role": "other", "x": list(DURATIONS), "values": rounded(1 / np.pi / np.sqrt(duration) for duration in DURATIONS)},
                    {"name": "PathTube", "role": "pathtube", "x": list(DURATIONS), "values": rounded(points)}]}]})
