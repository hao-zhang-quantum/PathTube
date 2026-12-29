"""X of every qubit after every step, for several kicks, and the formula for the solvable one."""
import numpy as np

from common import example, grid, rounded, write

CHANGES, STEPS, QUBITS = (-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3), 11, 13

program = example("dual_unitary_circuit")
maps, edges, largest_error, steps = [], [], 0.0, range(STEPS + 1)
for change in CHANGES:
    program["KICK"] = np.pi / 4 + change
    rows = np.zeros((QUBITS, STEPS + 1))
    rows[0, 0] = 1
    for step in steps[1:]:
        for qubit in range(QUBITS):
            result = program["signal"](qubit, step).compute()
            rows[qubit, step] = result.value
            largest_error = max(largest_error, result.estimated_error)
    maps.append(grid(rows))
    edges.append(rounded(rows[step, step] for step in steps))
    print(change, edges[-1], flush=True)

time = {"label": "steps $t$", "low": -0.5, "high": STEPS + 0.5, "ticks": [0, 2, 4, 6, 8, 10]}
write("dual_unitary_circuit", {
    "control": "Kick", "labels": [f"$b = \\pi/4 {'-' if change < 0 else '+'} {abs(change):g}$" if change else "$b = \\pi/4$" for change in CHANGES],
    "start": CHANGES.index(0.0), "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": 1, "count": STEPS + 1},
         "y": {"label": "qubit $n$", "first": 0, "step": 1, "count": QUBITS, "ticks": [0, 2, 4, 6, 8, 10, 12]},
         "value": {"label": "$\\langle X_n(t) \\rangle$", "scale": "diverging", "limit": 1, "root": True, "ticks": [-1, -0.3, 0, 0.3, 1]}, "frames": maps},
        {"kind": "curve", "x": time, "y": {"label": "$\\langle X_n(t) \\rangle$ on the edge, $n = t$", "low": -0.7, "high": 1.05, "ticks": [-0.5, 0, 0.5, 1]},
         "series": [{"name": "exact, $b = \\pi/4$", "role": "exact", "x": list(steps), "values": rounded(np.cos(2 * program["FIELD"]) ** step for step in steps)},
                    {"name": "PathTube", "role": "pathtube", "x": list(steps), "frames": edges}]}]})
