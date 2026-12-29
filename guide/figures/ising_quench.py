"""Magnetization in the middle for every time and transverse field, for several fields along z, and one transverse field with the exact curve for g = 0."""
import numpy as np

from common import example, grid, rounded, write

ALONG, FIELDS, TIMES, AT, LIMIT, INNER = (0.0, 0.05, 0.1, 0.2, 0.4), np.linspace(0, 1, 11), np.linspace(0, 4, 21), 0.5, 0.02, 4
FINE = np.linspace(0, 4, 81)

program = example("ising_quench")
pt, z, middle = program["pt"], program["z"], program["MIDDLE"]
maps, points, errors, largest_error = [], [], [], 0.0
for along in ALONG:
    rows, row_errors = [], []
    for field in FIELDS:
        evolution = pt.time_evolution(program["hamiltonian"](field) - along * sum(z), TIMES[-1], time_step=TIMES[1] / INNER)
        series = pt.expectation(z[middle], program["qubits"].all_zeros(), evolution).time_series(target_error=0.01)
        rows.append(series.values[::INNER])
        row_errors.append(series.estimated_errors[::INNER])
        if abs(field - AT) < 1e-9:
            points.append(rounded(rows[-1]))
            errors.append(rounded(row_errors[-1]))
    hidden = np.array(row_errors) > LIMIT
    largest_error = max(largest_error, np.array(row_errors)[~hidden].max())
    maps.append(grid(rows, 1.0, hidden))
    print(along, "hidden", hidden.sum(), "error at h = 0.5", max(errors[-1]), flush=True)
exact = rounded(program["exact"](AT, time) for time in FINE)
print("largest deviation", max(abs(np.array(points[0]) - np.array(exact[::4]))))

time = {"label": "time $Jt$", "low": 0, "high": 4, "ticks": [0, 1, 2, 3, 4]}
write("ising_quench", {
    "control": "Field along z", "labels": [f"$g = {along:g}\\,J$" if along else "$g = 0$" for along in ALONG], "start": 0, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": TIMES[1], "count": len(TIMES)},
         "y": {"label": "transverse field $h/J$", "first": 0, "step": 0.1, "count": len(FIELDS), "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "value": {"label": "$\\langle Z \\rangle$", "scale": "sequential", "limit": 1, "root": False, "ticks": [0, 0.25, 0.5, 0.75, 1]}, "frames": maps},
        {"kind": "curve", "x": time, "y": {"label": "$\\langle Z \\rangle$ at $h = 0.5\\,J$", "low": 0.5, "high": 1.02, "ticks": [0.5, 0.6, 0.7, 0.8, 0.9, 1]},
         "series": [{"name": "exact, $g = 0$", "role": "exact", "x": rounded(FINE), "values": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(TIMES), "frames": points, "errors": errors}]}]})
