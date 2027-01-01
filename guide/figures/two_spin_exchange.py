"""The z component of the first spin against time and field difference, and the curve for one field difference with the formula."""
import numpy as np

from common import example, grid, rounded, write

DIFFERENCES, SHOWN, DURATION, STEPS = np.linspace(-3, 3, 25), (0.0, 0.5, 1.0, 2.0, 3.0), 4 * np.pi, 160
FINE, EVERY = np.linspace(0, DURATION, 321), 4

program = example("two_spin_exchange")
pt, z, rows, largest_error = program["pt"], program["z"], [], 0.0
for difference in DIFFERENCES:
    hamiltonian = program["EXCHANGE"] * program["product"] + difference / 4 * (z[0] - z[1])
    series = pt.expectation(z[0] / 2, program["up_down"], pt.time_evolution(hamiltonian, DURATION, time_step=DURATION / STEPS)).time_series(target_error=5e-3)
    rows.append(np.clip(series.values, -0.5, 0.5))
    largest_error = max(largest_error, series.estimated_errors.max())
points, exact = [rows[int(np.argmin(abs(DIFFERENCES - shown)))][::EVERY] for shown in SHOWN], []
for shown, values in zip(SHOWN, points):
    program["FIELD_DIFFERENCE"] = shown
    exact.append(program["exact"](FINE))
    print(shown, "largest deviation", max(abs(values - exact[-1][::2 * EVERY])), flush=True)
time = {"label": "time $Jt$", "low": 0, "high": DURATION, "ticks": [0, 2, 4, 6, 8, 10, 12]}
write("two_spin_exchange", {
    "control": "Field difference", "labels": [f"$b = {shown:g}\\,J$" for shown in SHOWN], "start": 2, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": DURATION / STEPS, "count": STEPS + 1}, "position": list(SHOWN),
         "y": {"label": "field difference $b/J$", "first": -3, "step": DIFFERENCES[1] - DIFFERENCES[0], "count": len(DIFFERENCES), "ticks": [-3, -2, -1, 0, 1, 2, 3]},
         "value": {"label": "$S_{1z}$", "scale": "diverging", "limit": 0.5, "root": False, "ticks": [-0.5, -0.25, 0, 0.25, 0.5]}, "frames": [grid(rows, 0.5)] * len(SHOWN)},
        {"kind": "curve", "x": time, "y": {"label": "$S_{1z}$", "low": -0.55, "high": 0.55, "ticks": [-0.5, -0.25, 0, 0.25, 0.5]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": [rounded(one) for one in exact]},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(np.linspace(0, DURATION, STEPS // EVERY + 1)), "frames": [rounded(one) for one in points]}]}]})
