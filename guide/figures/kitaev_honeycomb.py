"""Correlation on the three kinds of bonds for every time and coupling of the z bonds, and equal couplings with the exact curve."""
import numpy as np

from common import example, grid, rounded, write

STRONG, TIMES, INNER, LIMIT = np.linspace(0, 2, 9), np.linspace(0, 0.5, 11), 4, 0.03

program = example("kitaev_honeycomb")
pt, qubits, paulis = program["pt"], program["qubits"], program["paulis"]
maps, points, errors, exact, largest_error = [], [], [], [], 0.0
for name in "xyz":
    i, j = program["in_the_middle"][name]
    rows, row_errors = [], []
    for strong in STRONG:
        hamiltonian = program["hamiltonian"]({"x": 1.0, "y": 1.0, "z": float(strong)})
        evolution = pt.time_evolution(hamiltonian, TIMES[-1], time_step=TIMES[1] / INNER)
        series = pt.expectation(paulis[name][i] * paulis[name][j], qubits.all_zeros(), evolution).time_series(target_error=0.02, largest_window=23)
        rows.append(series.values[::INNER])
        row_errors.append(series.estimated_errors[::INNER])
        print(name, strong, rounded(row_errors[-1])[-3:], series.elapsed_seconds if hasattr(series, 'elapsed_seconds') else '', flush=True)
    hidden = np.array(row_errors) > LIMIT
    largest_error = max(largest_error, np.array(row_errors)[~hidden].max())
    maps.append(grid(rows, 1.0, hidden))
    at = int(np.argmin(abs(STRONG - 1)))
    points.append([None if hide else value for value, hide in zip(rounded(rows[at]), hidden[at])])
    errors.append(rounded(row_errors[at]))
    exact.append(rounded(program["exact"](name, {"x": 1.0, "y": 1.0, "z": 1.0}, time, samples=3000) for time in TIMES))
    print(name, "hidden", hidden.sum(), points[-1], exact[-1], flush=True)

time = {"label": "time $Kt$", "low": 0, "high": 0.5, "ticks": [0, 0.1, 0.2, 0.3, 0.4, 0.5]}
write("kitaev_honeycomb", {
    "control": "Bond", "labels": ["$X X$", "$Y Y$", "$Z Z$"], "start": 2, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": TIMES[1], "count": len(TIMES)},
         "y": {"label": "coupling $K_z/K$", "first": 0, "step": STRONG[1], "count": len(STRONG), "ticks": [0, 0.5, 1, 1.5, 2]},
         "value": {"label": "correlation", "scale": "diverging", "limit": 1, "root": False, "ticks": [-1, -0.5, 0, 0.5, 1]}, "frames": maps},
        {"kind": "curve", "x": time, "y": {"label": "correlation at $K_z = K$", "low": -0.1, "high": 1.02, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(TIMES), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(TIMES), "frames": points, "errors": errors}]}]})
