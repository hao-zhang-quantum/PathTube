"""Correlation at every distance and time, for several strengths of the repulsion. At J t = 1 also a shorter chain that is solved exactly."""
import numpy as np

from common import example, grid, rounded, write

REPULSIONS, STEP, COLUMNS, REACH, SHOWN = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0), 0.05, 31, 8, 0.005
SHORT, LIMIT, AT = 22, 0.16, 20                                 # sites of the shorter chain, end of the colours, column with J t = 1

program = example("fermion_light_cone")
pt, z, middle, maps, points, errors, short, largest_error = program["pt"], program["z"], program["MIDDLE"], [], [], [], [], 0.0


def series(observable, repulsion):
    evolution = pt.time_evolution(program["hamiltonian"](repulsion), (COLUMNS - 1) * STEP, time_step=STEP / 2)
    found = pt.expectation(observable, program["qubits"].neel_state(), evolution).time_series(target_error=0.002)
    return found.values[::2], found.estimated_errors[::2]


for repulsion in REPULSIONS:
    single = [series(z[middle + place], repulsion) for place in range(2)]
    rows, row_errors = [], []
    for distance in range(1, REACH + 1):
        pair, pair_error = series(z[middle] * z[middle + distance], repulsion)
        (one, one_error), (two, two_error) = single[0], single[distance % 2]
        rows.append((pair - one * two) / 4)
        row_errors.append((pair_error + abs(one) * two_error + abs(two) * one_error) / 4)
    rows, row_errors = np.array(rows), np.array(row_errors)
    hidden = row_errors > SHOWN
    largest_error = max(largest_error, row_errors[~hidden].max())
    maps.append(grid(rows, LIMIT, hidden))
    points.append([None if hide else value for value, hide in zip(rounded(rows[:, AT]), hidden[:, AT])])
    errors.append(rounded(row_errors[:, AT]))
    short.append(rounded(program["short_chain"](SHORT, AT * STEP, repulsion)))
    print(repulsion, "hidden", hidden.sum(), *(f"\n   {d}: {a} ± {b}, exact {c}" for d, a, b, c in zip(range(1, REACH + 1), points[-1], errors[-1], short[-1])), flush=True)

fine = np.arange(1, REACH + 1)
write("fermion_light_cone", {
    "control": "Repulsion", "labels": [f"$V = {repulsion:g}\\,J$" if repulsion else "$V = 0$" for repulsion in REPULSIONS], "start": REPULSIONS.index(2.0),
    "error": largest_error,
    "panels": [
        {"kind": "map", "x": {"label": "time $Jt$", "first": 0, "step": STEP, "count": COLUMNS, "ticks": [0, 0.5, 1, 1.5]},
         "y": {"label": "distance $d$ (sites)", "first": 1, "step": 1, "count": REACH, "ticks": list(range(1, REACH + 1))},
         "value": {"label": "correlation $C(d, t)$", "scale": "diverging", "limit": LIMIT, "root": True, "ticks": [-0.15, -0.05, 0, 0.05, 0.15]},
         "line": {"x": [0, 1.525], "y": [0, 6.1], "name": "$d = 4Jt$"}, "frames": maps},
        {"kind": "curve", "x": {"label": "distance $d$ (sites)", "low": 0.5, "high": REACH + 0.5, "ticks": list(range(1, REACH + 1))},
         "y": {"label": "correlation $C(d, t)$ at $Jt = 1$", "low": -0.16, "high": 0.12, "ticks": [-0.15, -0.1, -0.05, 0, 0.05, 0.1]},
         "series": [{"name": f"exact, {SHORT} sites", "role": "exact", "x": rounded(fine), "frames": short},
                    {"name": "free, $V = 0$", "role": "other", "x": rounded(fine), "values": rounded(program["exact"](d, AT * STEP) for d in fine)},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(fine), "frames": points, "errors": errors}]}]})
