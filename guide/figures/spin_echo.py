"""X of every spin at every time, for several couplings, and the average with the exact curve."""
import numpy as np

from common import example, grid, rounded, write

COUPLINGS, TIMES = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3), np.linspace(0, 15, 76)
FINE = np.linspace(0, 15, 301)

program = example("spin_echo")
pt, x, z, spins, pulse_time = (program[name] for name in ("pt", "x", "z", "SPINS", "PULSE_TIME"))
free = program["hamiltonian"]
state = program["qubits"].product_state([[1, 1]] * spins)
maps, points, exact, largest_error = [], [], [], 0.0
for coupling in COUPLINGS:
    program["COUPLING"] = coupling
    hamiltonian = free + coupling / 4 * sum(z[i] * z[i + 1] for i in range(spins - 1))
    rows = np.zeros((spins, len(TIMES)))
    for column, time in enumerate(TIMES):
        evolution = pt.time_evolution(hamiltonian, min(time, pulse_time))
        if time > pulse_time:
            evolution = evolution.then(program["pulse"]).then(pt.time_evolution(hamiltonian, time - pulse_time))
        for spin in range(spins):
            result = pt.expectation(x[spin], state, evolution).compute()
            rows[spin, column] = result.value
            largest_error = max(largest_error, result.estimated_error)
    maps.append(grid(rows))
    points.append(rounded(rows.mean(axis=0)))
    exact.append(rounded(program["exact"](time) for time in FINE))
    print(coupling, "largest deviation", max(abs(np.array(points[-1]) - np.array(exact[-1][::4]))), flush=True)

time = {"label": "time $t$", "low": 0, "high": 15, "ticks": [0, 3, 6, 9, 12, 15]}
write("spin_echo", {
    "control": "Coupling", "labels": [f"$J = {coupling:g}$" for coupling in COUPLINGS], "start": 0, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": TIMES[1], "count": len(TIMES)},
         "y": {"label": "spin", "first": 0, "step": 1, "count": spins, "ticks": [0, 5, 10, 15]},
         "value": {"label": "$\\langle X_i(t) \\rangle$", "scale": "diverging", "limit": 1, "root": False, "ticks": [-1, -0.5, 0, 0.5, 1]}, "frames": maps},
        {"kind": "curve", "x": time, "y": {"label": "average of $\\langle X_i(t) \\rangle$", "low": -0.5, "high": 1.05, "ticks": [-0.5, 0, 0.5, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(TIMES), "frames": points}]}]})
