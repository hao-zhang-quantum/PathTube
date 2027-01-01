"""The x component of the spin against time and angle to the field, and the curve for one angle with the formula."""
import numpy as np

from common import example, grid, rounded, write

ANGLES, SHOWN, DURATION, STEPS = np.radians(np.arange(0, 181, 10)), (30, 60, 90, 120, 150), 4 * np.pi, 96
FINE, EVERY = np.linspace(0, DURATION, 241), 3

program = example("larmor_precession")
pt, qubits, rows, largest_error = program["pt"], program["qubits"], [], 0.0
hamiltonian = -sum(program["FIELD"][axis] * program["spin"][axis] for axis in range(3))
for angle in ANGLES:
    start = qubits.product_state([[np.cos(angle / 2), np.sin(angle / 2)]])
    series = pt.expectation(program["spin"][0], start, pt.time_evolution(hamiltonian, DURATION, time_step=DURATION / STEPS)).time_series()
    rows.append(series.values)
    largest_error = max(largest_error, series.estimated_errors.max())
points, exact = [rows[angle // 10][::EVERY] for angle in SHOWN], []
for angle in SHOWN:
    program["ANGLE"] = np.radians(angle)
    exact.append([program["exact"](time)[0] for time in FINE])
time = {"label": "time $Bt$", "low": 0, "high": DURATION, "ticks": [0, 2, 4, 6, 8, 10, 12]}
write("larmor_precession", {
    "control": "Angle", "labels": [f"$\\alpha = {angle}°$" for angle in SHOWN], "start": 1, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": DURATION / STEPS, "count": STEPS + 1}, "position": list(SHOWN),
         "y": {"label": "angle $\\alpha$ to the field (degrees)", "first": 0, "step": 10, "count": len(ANGLES), "ticks": [0, 45, 90, 135, 180]},
         "value": {"label": "$S_x$", "scale": "diverging", "limit": 0.5, "root": False, "ticks": [-0.5, -0.25, 0, 0.25, 0.5]}, "frames": [grid(rows, 0.5)] * len(SHOWN)},
        {"kind": "curve", "x": time, "y": {"label": "$S_x$", "low": -0.55, "high": 0.55, "ticks": [-0.5, -0.25, 0, 0.25, 0.5]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": [rounded(one) for one in exact]},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(np.linspace(0, DURATION, STEPS // EVERY + 1)), "frames": [rounded(one) for one in points]}]}]})
