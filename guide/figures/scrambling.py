"""Average correlator for a flip on every qubit after each number of cycles, and the qubit of the program with the exact average."""
import numpy as np

from common import example, grid, rounded, write

CYCLES, CIRCUITS = range(1, 13), 20

program = example("scrambling")
pt, qubits, lattice, measured, flipped = (program[name] for name in ("pt", "qubits", "lattice", "MEASURED", "FLIPPED"))
places, exact, largest_error = np.array([lattice.position(site) for site in range(len(lattice))]), [], 0.0
others = [site for site in range(len(lattice)) if site != measured]
average = np.full((len(CYCLES), len(lattice)), np.nan)
for row, cycles in enumerate(CYCLES):
    circuits = [pt.Circuit([pt.gates.unitary(matrix, *where) for matrix, where in program["random_gates"](cycles, seed)]) for seed in range(CIRCUITS)]
    for site in others:
        results = [pt.otoc(circuit, qubits.pauli_x[site], qubits.pauli_z[measured], qubits.all_zeros()).compute() for circuit in circuits]
        average[row, site] = np.mean([result.value for result in results])
        largest_error = max(largest_error, max(result.estimated_error for result in results))
    exact.append(np.mean([program["exact"](cycles, seed) for seed in range(CIRCUITS)]))
    print(cycles, "deviation", average[row, flipped] - exact[-1], np.round(average[row], 3), flush=True)

write("scrambling", {
    "control": "Cycles", "labels": [str(cycles) for cycles in CYCLES], "start": 4, "error": largest_error,
    "panels": [
        {"kind": "device", "positions": [[int(column), int(row)] for row, column in places], "bonds": [list(bond) for bond in lattice.bonds], "marked": measured,
         "value": {"label": "average correlator", "scale": "diverging", "limit": 1, "root": False, "ticks": [-1, -0.5, 0, 0.5, 1]},
         "frames": [grid([row], 1.0, np.isnan([row])) for row in average]},
        {"kind": "curve", "x": {"label": "cycles", "low": 0, "high": 12.5, "ticks": [0, 2, 4, 6, 8, 10, 12]},
         "y": {"label": "average correlator", "low": -0.6, "high": 1.05, "ticks": [-0.5, 0, 0.5, 1]}, "position": list(CYCLES),
         "series": [{"name": "exact", "role": "exact", "x": list(CYCLES), "values": rounded(exact)},
                    {"name": "PathTube", "role": "pathtube", "x": list(CYCLES), "values": rounded(average[:, flipped])}]}]})
