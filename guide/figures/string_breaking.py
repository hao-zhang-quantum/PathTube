"""Density of charges on every bond for all times, for several tensions, and the first bond inside the string with the exact curve."""
import numpy as np

from common import example, grid, rounded, write

TENSIONS, STEPS, EVERY, END = (0.0, 0.3, 0.6), 400, 10, 4.0                      # the values of the experiment

maps, points, exact, largest_error = [], [], [], 0.0
for tension in TENSIONS:
    program = example("string_breaking")
    pt, z, IONS = program["pt"], program["z"], program["IONS"]
    change = tension - program["TENSION"]
    program["fields"] += change                                                   # in place, so that exact() sees it
    evolution = pt.time_evolution(program["hamiltonian"] - change * sum(z), END, time_step=END / STEPS)
    start = program["qubits"].computational_basis_state(program["first_state"])
    inner = [(1 - z[bond - 1] * z[bond]) / 2 for bond in range(1, IONS)]
    outer = [(1 + z[0]) / 2, (1 + z[IONS - 1]) / 2]                               # the ions outside of the chain point down
    found = [pt.expectation(what, start, evolution).time_series(target_error=0.01) for what in [outer[0]] + inner + [outer[1]]]
    maps.append(grid([series.values[::EVERY] for series in found], 0.5))
    points.append(rounded(found[1].values[::EVERY]))
    largest_error = max(largest_error, max(series.estimated_errors.max() for series in found))
    exact.append(rounded(program["exact"]((1,), time)[0] if time else 0.0 for time in found[1].times[::EVERY]))
    print(tension, "largest deviation", max(abs(np.array(points[-1]) - np.array(exact[-1]))), "error", largest_error, flush=True)

times = np.linspace(0, END, STEPS // EVERY + 1)
time = {"label": "time $Jt$", "low": 0, "high": END, "ticks": [0, 1, 2, 3, 4]}
write("string_breaking", {
    "control": "Tension", "labels": [f"$h = {tension:g}\\,J$" if tension else "$h = 0$" for tension in TENSIONS], "start": 2, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": times[1], "count": len(times)},
         "y": {"label": "bond", "first": 0, "step": 1, "count": IONS + 1, "ticks": [0, 3, 6, 9, 12]},
         "value": {"label": "density of charges", "scale": "sequential", "limit": 0.5, "root": False, "ticks": [0, 0.1, 0.2, 0.3, 0.4, 0.5]}, "frames": maps},
        {"kind": "curve", "x": time, "y": {"label": "density on bond 1", "low": 0, "high": 0.5, "ticks": [0, 0.1, 0.2, 0.3, 0.4, 0.5]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(times), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(times), "frames": points}]}]})
