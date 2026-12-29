"""Probability of a flip for every frequency and time, for several strengths of the drive, and one frequency with the exact curve."""
import numpy as np

from common import example, grid, rounded, write

STRENGTHS, FREQUENCIES, TIMES, AT = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4), np.linspace(0.5, 1.5, 41), np.linspace(0, 60, 121), 0.9
FINE, EVERY, FINER = np.linspace(0, 60, 241), 4, 20

program = example("rabi_oscillation")
pt, x, y, z = program["pt"], program["x"], program["y"], program["z"]
maps, points, errors, exact, largest_error = [], [], [], [], 0.0
for strength in STRENGTHS:
    program["STRENGTH"], rows = strength, []
    for frequency in FREQUENCIES:
        evolution = pt.time_evolution(lambda t: z / 2 + strength / 2 * (np.cos(frequency * t) * x + np.sin(frequency * t) * y), TIMES[-1], time_step=TIMES[1] / FINER)
        series = pt.expectation((1 - z) / 2, program["qubits"].all_zeros(), evolution).time_series(target_error=1e-3)
        rows.append(series.values[::FINER])
        largest_error = max(largest_error, series.estimated_errors.max())
        if abs(frequency - AT) < 1e-9:
            points.append(rounded(series.values[::FINER * EVERY]))
            errors.append(rounded(series.estimated_errors[::FINER * EVERY]))
    maps.append(grid(np.clip(rows, 0, 1)))
    exact.append(rounded(program["exact"](AT, time) for time in FINE))
    print(strength, "largest deviation at", AT, max(abs(np.array(points[-1]) - np.array(exact[-1][::2 * EVERY]))), flush=True)

time = {"label": "time $\\omega_0 t$", "low": 0, "high": 60, "ticks": [0, 10, 20, 30, 40, 50, 60]}
write("rabi_oscillation", {
    "control": "Strength", "labels": [f"$\\Omega = {strength:g}\\,\\omega_0$" for strength in STRENGTHS], "start": STRENGTHS.index(0.2), "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": TIMES[1], "count": len(TIMES)},
         "y": {"label": "frequency $\\omega/\\omega_0$", "first": 0.5, "step": 0.025, "count": len(FREQUENCIES), "ticks": [0.6, 0.8, 1, 1.2, 1.4]},
         "value": {"label": "probability of a flip", "scale": "sequential", "limit": 1, "root": False, "ticks": [0, 0.25, 0.5, 0.75, 1]}, "frames": maps},
        {"kind": "curve", "x": time, "y": {"label": "probability at $\\omega = 0.9\\,\\omega_0$", "low": 0, "high": 1, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(TIMES[::EVERY]), "frames": points, "errors": errors}]}]})
