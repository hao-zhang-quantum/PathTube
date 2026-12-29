"""Z of every qubit after every gate, for several angles of the first gate, and the product of all X with the formula."""
import numpy as np

from common import example, grid, rounded, write

QUBITS, ANGLES, FINE, PHASES = 10, np.arange(0, 9) / 8, np.linspace(0, np.pi, 241), np.linspace(0, np.pi, 41)

program = example("ghz_states")
pt = program["pt"]
qubits, maps, points, exact, largest_error = pt.Qubits(QUBITS), [], [], [], 0.0
all_x = program["prod"](qubits.pauli_x)
for share in ANGLES:
    prepare = [pt.gates.rotation_y(0, share * np.pi)] + [pt.gates.controlled_not(i, i + 1) for i in range(QUBITS - 1)]
    rows = np.ones((QUBITS, QUBITS + 1))
    for count in range(1, QUBITS + 1):
        for qubit in range(QUBITS):
            result = pt.expectation(qubits.pauli_z[qubit], qubits.all_zeros(), pt.Circuit(prepare[:count])).compute()
            rows[qubit, count] = result.value
            largest_error = max(largest_error, result.estimated_error)
    maps.append(grid(rows))
    results = [pt.expectation(all_x, qubits.all_zeros(), pt.Circuit(prepare + [pt.gates.rotation_z(i, phase) for i in range(QUBITS)])).compute() for phase in PHASES]
    points.append(rounded(result.value for result in results))
    exact.append(rounded(np.sin(share * np.pi) * np.cos(QUBITS * FINE)))
    print(share, "largest deviation", max(abs(np.array(points[-1]) - np.array(exact[-1][::6]))), flush=True)

names = ["0", "\\pi/8", "\\pi/4", "3\\pi/8", "\\pi/2", "5\\pi/8", "3\\pi/4", "7\\pi/8", "\\pi"]
write("ghz_states", {
    "control": "First gate", "labels": [f"$\\theta = {name}$" for name in names], "start": 4, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {"label": "gates applied", "first": 0, "step": 1, "count": QUBITS + 1, "ticks": [0, 2, 4, 6, 8, 10]},
         "y": {"label": "qubit", "first": 0, "step": 1, "count": QUBITS, "ticks": [0, 3, 6, 9]},
         "value": {"label": "$\\langle Z \\rangle$", "scale": "diverging", "limit": 1, "root": False, "ticks": [-1, -0.5, 0, 0.5, 1]}, "frames": maps},
        {"kind": "curve", "x": {"label": "angle $\\varphi$", "low": 0, "high": np.pi, "ticks": [0, 0.5, 1, 1.5, 2, 2.5, 3]},
         "y": {"label": "$\\langle X_1 X_2 \\cdots X_{10} \\rangle$", "low": -1.05, "high": 1.05, "ticks": [-1, -0.5, 0, 0.5, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(PHASES), "frames": points}]}]})
