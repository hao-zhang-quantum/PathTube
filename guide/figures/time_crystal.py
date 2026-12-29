"""Every qubit after each cycle compared with its first value, for several strengths of the drive, and the average with the exact values."""
import numpy as np

from common import example, grid, rounded, write

STRENGTHS, CYCLES = (0.6, 0.7, 0.8, 0.9, 0.97, 1.0), 40

program = example("time_crystal")
pt, qubits, QUBITS = program["pt"], program["qubits"], program["QUBITS"]
start = qubits.computational_basis_state(program["first_state"])
maps, points, exact, largest_error = [], [], [], 0.0
for strength in STRENGTHS:
    turns, couplings, fields = (program["cycle"](strength)[part] for part in (slice(0, QUBITS), slice(QUBITS, 2 * QUBITS - 1), slice(2 * QUBITS - 1, None)))
    circuit = pt.Circuit(CYCLES * (turns + couplings[::2] + couplings[1::2] + fields))              # four layers for each cycle
    found = [pt.expectation(sign * z, start, circuit).time_series() for sign, z in zip(program["signs"], qubits.pauli_z)]
    # Z changes only in the first layer of a cycle. The qubits at the ends begin the next cycle one layer earlier, so the third layer is read.
    rows = np.array([series.values[[0] + [4 * cycles + 3 for cycles in range(CYCLES)]] for series in found])
    largest_error = max(largest_error, max(series.estimated_errors.max() for series in found))
    maps.append(grid(rows))
    points.append(rounded(rows.mean(axis=0)))
    exact.append(rounded(program["exact"](cycles, strength) for cycles in range(CYCLES + 1)))
    print(strength, "layers", found[0].times[-1], "largest deviation", max(abs(np.array(points[-1]) - np.array(exact[-1]))), flush=True)

cycles = {"label": "cycles", "low": 0, "high": CYCLES, "ticks": [0, 10, 20, 30, 40]}
write("time_crystal", {
    "control": "Strength of the drive", "labels": [f"$g = {strength:g}$" for strength in STRENGTHS], "start": 4, "error": largest_error,
    "panels": [
        {"kind": "map", "x": {**cycles, "first": 0, "step": 1, "count": CYCLES + 1},
         "y": {"label": "qubit", "first": 0, "step": 1, "count": QUBITS, "ticks": [0, 5, 10, 15]},
         "value": {"label": "$s_i \\langle Z_i \\rangle$", "scale": "diverging", "limit": 1, "root": False, "ticks": [-1, -0.5, 0, 0.5, 1]}, "frames": maps},
        {"kind": "curve", "x": cycles, "y": {"label": "average $A$", "low": -1.05, "high": 1.05, "ticks": [-1, -0.5, 0, 0.5, 1]},
         "series": [{"name": "exact", "role": "exact", "x": list(range(CYCLES + 1)), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": list(range(CYCLES + 1)), "frames": points}]}]})
