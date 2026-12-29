"""Probability of the excited state during the sweep for every gap, for several speeds, and the final value with the formula."""
import numpy as np

from common import example, grid, rounded, write

SPEEDS, GAPS, REACH, COLUMNS = (0.25, 0.5, 1.0, 2.0, 4.0), np.linspace(0, 2, 21), 10.0, 101         # energy differences up to REACH
FINE = np.linspace(0, 2, 161)

program = example("landau_zener")
pt, x, z, qubits = program["pt"], program["x"], program["z"], program["qubits"]
maps, points, exact, largest_error = [], [], [], 0.0
for speed in SPEEDS:
    half, every = REACH / speed, max(1, round(2 * REACH / speed / (COLUMNS - 1) / 0.02))
    rows = []
    for gap in GAPS:
        gap = max(gap, 1e-9)
        start = np.arctan2(gap, -REACH)
        state = qubits.product_state([[-np.sin(start / 2), np.cos(start / 2)]])
        sweep = pt.time_evolution(lambda t: speed * (t - half) / 2 * z + gap / 2 * x, 2 * half, time_step=2 * half / (COLUMNS - 1) / every)
        along_z, along_x = (pt.expectation(observable, state, sweep).time_series(target_error=2e-3) for observable in (z, x))
        largest_error = max(largest_error, along_z.estimated_errors.max(), along_x.estimated_errors.max())
        angle = np.arctan2(gap, speed * (along_z.times - half))
        rows.append(np.clip((1 + np.cos(angle) * along_z.values + np.sin(angle) * along_x.values) / 2, 0, 1)[::every])
    maps.append(grid(rows))
    points.append(rounded(row[-1] for row in rows))
    exact.append(rounded(np.exp(-np.pi * FINE ** 2 / 2 / speed)))
    print(speed, "largest deviation", max(abs(np.array(points[-1]) - np.array(exact[-1][::8]))), flush=True)

gap = {"label": "gap $\\Delta$", "low": 0, "high": 2, "ticks": [0, 0.5, 1, 1.5, 2]}
write("landau_zener", {
    "control": "Speed", "labels": [f"$v = {speed:g}$" for speed in SPEEDS], "start": 2, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {"label": "energy difference $vt$", "first": -REACH, "step": 2 * REACH / (COLUMNS - 1), "count": COLUMNS, "ticks": [-10, -5, 0, 5, 10]},
         "y": {**gap, "first": 0, "step": GAPS[1], "count": len(GAPS)},
         "value": {"label": "probability of the excited state", "scale": "sequential", "limit": 1, "root": False, "ticks": [0, 0.25, 0.5, 0.75, 1]}, "frames": maps},
        {"kind": "curve", "x": gap, "y": {"label": "probability after the sweep", "low": 0, "high": 1.02, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(GAPS), "frames": points}]}]})
