"""Probability of every flavour for each flavour at the start, and the probability of the first flavour over a long distance with the formula."""
import numpy as np

from common import example, grid, rounded, write

NEAR, STEPS, FAR, FINE = 1200, 240, np.linspace(0, 18000, 73), np.linspace(0, 18000, 1441)

program = example("neutrino_oscillations")
pt, maps, points, exact, largest_error = program["pt"], [], [], [], 0.0
for flavour in range(3):
    program["START"], rows = flavour, []
    start = program["qubits"].computational_basis_state([int(other == flavour) for other in range(3)])
    for other in range(3):
        evolution = pt.time_evolution(program["hamiltonian"], NEAR, time_step=NEAR / STEPS)
        series = pt.expectation(program["has_flavour"][other], start, evolution).time_series(target_error=1e-3)
        rows.append(np.clip(series.values, 0, 1))
        largest_error = max(largest_error, series.estimated_errors.max())
    maps.append(grid(rows))
    evolution = pt.time_evolution(program["hamiltonian"], FAR[-1], time_step=5.0)
    series = pt.expectation(program["has_flavour"][flavour], start, evolution).time_series(target_error=1e-3)
    largest_error = max(largest_error, series.estimated_errors.max())
    points.append(series.values[::50])
    exact.append([program["exact"](ratio)[flavour] for ratio in FINE])
    print(flavour, "largest deviation", max(abs(points[-1] - exact[-1][::20])), flush=True)
write("neutrino_oscillations", {
    "control": "Start", "labels": ["electron neutrino", "muon neutrino", "tau neutrino"], "start": 1, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {"label": "$L/E$ (km/GeV)", "first": 0, "step": NEAR / STEPS, "count": STEPS + 1, "ticks": [0, 200, 400, 600, 800, 1000, 1200]},
         "y": {"label": "flavour (0 electron, 1 muon, 2 tau)", "first": 0, "step": 1, "count": 3, "ticks": [0, 1, 2]},
         "value": {"label": "probability", "scale": "sequential", "limit": 1, "root": True, "ticks": [0, 0.05, 0.2, 0.5, 1]}, "frames": maps},
        {"kind": "curve", "x": {"label": "$L/E$ (km/GeV)", "low": 0, "high": FAR[-1], "ticks": [0, 3000, 6000, 9000, 12000, 15000, 18000]},
         "y": {"label": "probability of the first flavour", "low": 0, "high": 1.02, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": [rounded(one) for one in exact]},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(FAR), "frames": [rounded(one) for one in points]}]}]})
