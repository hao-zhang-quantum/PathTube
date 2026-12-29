"""Derivatives with respect to the fields at every distance and time, for several fields, and the profile at J t = 3 with the exact values."""
import numpy as np

from common import example, grid, rounded, write

FIELDS, TIMES, REACH, AT, LIMIT = (0.3, 0.5, 0.7, 1.0), np.linspace(0, 4, 21), 8, 15, 1.0

program = example("linear_response")
pt, x, z, middle, spins = program["pt"], program["x"], program["z"], program["MIDDLE"], program["SPINS"]
maps, points, errors, exact, largest_error = [], [], [], [], 0.0
for field in FIELDS:
    program["FIELD"] = field
    hamiltonian = -sum(z[i] * z[j] for i, j in program["qubits"].lattice.bonds) - field * sum(x)
    rows, row_errors = np.zeros((REACH + 1, len(TIMES))), np.zeros((REACH + 1, len(TIMES)))
    for column, time in enumerate(TIMES[1:], 1):
        problem = pt.expectation(x[middle], program["qubits"].all_zeros(), pt.time_evolution(hamiltonian, time, time_step=0.02))
        result = problem.compute(target_error=5e-4, method="linked_clusters")
        reach = 2 * min(field, 1) * time + 3                                 # farther away the response is smaller than the last digit
        for distance in range(REACH + 1):
            if distance <= reach:
                response = result.derivative(with_respect_to=-x[middle + distance])
                if np.isfinite(response.estimated_error):
                    rows[distance, column], row_errors[distance, column] = response.value, response.estimated_error
    reference = np.array([[program["exact"](distance, time) if time else 0 for time in TIMES] for distance in range(REACH + 1)])
    print(field, "largest deviation", abs(rows - reference).max(), "largest error", row_errors.max(), "largest value", abs(rows).max(), flush=True)
    largest_error = max(largest_error, row_errors.max())
    maps.append(grid(rows, LIMIT))
    points.append(rounded(rows[:, AT]))
    errors.append(rounded(row_errors[:, AT]))
    exact.append(rounded(reference[:, AT]))

distance = {"label": "distance $d$ (sites)", "low": -0.5, "high": REACH + 0.5, "ticks": list(range(REACH + 1))}
write("linear_response", {
    "control": "Field", "labels": [f"$h = {field:g}\\,J$" for field in FIELDS], "start": FIELDS.index(0.7), "error": largest_error,
    "panels": [
        {"kind": "map", "x": {"label": "time $Jt$", "first": 0, "step": TIMES[1], "count": len(TIMES), "ticks": [0, 1, 2, 3, 4]},
         "y": {**distance, "first": 0, "step": 1, "count": REACH + 1},
         "value": {"label": "$\\partial \\langle X \\rangle / \\partial h_j$", "scale": "diverging", "limit": LIMIT, "root": True, "ticks": [-1, -0.3, 0, 0.3, 1]}, "frames": maps},
        {"kind": "curve", "x": distance, "y": {"label": "derivative at $Jt = 3$", "low": -0.3, "high": 0.8, "ticks": [-0.2, 0, 0.2, 0.4, 0.6, 0.8]},
         "series": [{"name": "exact", "role": "exact", "x": list(range(REACH + 1)), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": list(range(REACH + 1)), "frames": points, "errors": errors}]}]})
