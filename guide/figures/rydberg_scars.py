"""Probability of the Rydberg state for every atom and time, for several first states, and the share of equal neighbours with the exact curve."""
import numpy as np

from common import example, grid, rounded, write

program = example("rydberg_scars")
pt, qubits, ATOMS, PERIOD = program["pt"], program["qubits"], program["ATOMS"], program["PERIOD"]
STATES = {"every second atom": program["first_state"], "every third atom": [int(atom % 3 == 1) for atom in range(ATOMS)], "no atom": [0] * ATOMS}
STEPS, EVERY = 1800, 30                                              # a step is 1/600 of a Rabi period
TIMES = np.arange(0, STEPS + 1, EVERY) / 600
FINE = np.linspace(0, 3, 301)

evolution = pt.time_evolution(program["hamiltonian"], 3 * PERIOD, time_step=PERIOD / 600)
maps, points, exact, largest_error = [], [], [], 0.0
for name, state in STATES.items():
    start = qubits.computational_basis_state(state)
    found = [pt.expectation(what, start, evolution).time_series(target_error=0.01) for what in program["excited"] + [program["same"]]]
    maps.append(grid([series.values[::EVERY] for series in found[:-1]]))
    points.append(rounded(found[-1].values[::EVERY]))
    largest_error = max(largest_error, max(series.estimated_errors.max() for series in found))
    program["exact"].__globals__["first_state"] = state
    exact.append(rounded(program["exact"](FINE)))
    print(name, "largest deviation", max(abs(np.array(points[-1]) - np.array(exact[-1][::5]))), "error", largest_error, flush=True)

time = {"label": "time in Rabi periods $\\Omega t/2\\pi$", "low": 0, "high": 3, "ticks": [0, 0.5, 1, 1.5, 2, 2.5, 3]}
write("rydberg_scars", {
    "control": "Excited at the beginning", "labels": list(STATES), "start": 0, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": TIMES[1], "count": len(TIMES)},
         "y": {"label": "atom", "first": 1, "step": 1, "count": ATOMS, "ticks": [1, 3, 5, 7, 9, 11]},
         "value": {"label": "probability of the Rydberg state", "scale": "sequential", "limit": 1, "root": False, "ticks": [0, 0.25, 0.5, 0.75, 1]}, "frames": maps},
        {"kind": "curve", "x": time, "y": {"label": "share of equal neighbours", "low": 0, "high": 1.02, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(TIMES), "frames": points}]}]})
