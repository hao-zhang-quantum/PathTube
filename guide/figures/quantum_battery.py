"""Stored energy after each number of cycles for all couplings, and one number of cycles with the formula."""
import numpy as np

from common import example, grid, rounded, write

COUPLINGS, CYCLES = np.linspace(0, np.pi / 2, 33), range(1, 13)
FINE = np.linspace(1e-6, np.pi / 2 - 1e-6, 321)

program = example("quantum_battery")
program["stored_energy"].__globals__["KICK"] = -np.pi / 4
results = [[program["stored_energy"](cycles, coupling).compute() for coupling in COUPLINGS] for cycles in CYCLES]
values = np.array([[result.value for result in row] for row in results])
exact = [rounded(program["exact"](cycles, coupling) for coupling in FINE) for cycles in CYCLES]
print("largest deviation", max(abs(values[row][1:-1] - np.array(exact[row])[10:-10:10]).max() for row in range(len(values))), values.min(), values.max(), flush=True)

coupling = {"label": "coupling $J$", "low": 0, "high": np.pi / 2, "ticks": [0, 0.4, 0.8, 1.2]}
write("quantum_battery", {
    "control": "Cycles", "labels": [str(cycles) for cycles in CYCLES], "start": 3, "error": max(result.estimated_error for row in results for result in row),
    "panels": [
        {"kind": "map", "x": {**coupling, "first": 0, "step": COUPLINGS[1], "count": len(COUPLINGS)},
         "y": {"label": "cycles", "first": 1, "step": 1, "count": len(CYCLES), "ticks": [2, 4, 6, 8, 10, 12]},
         "value": {"label": "stored energy $E/N$", "scale": "sequential", "limit": 1, "root": False, "ticks": [0, 0.25, 0.5, 0.75, 1]},
         "position": list(CYCLES), "frames": [grid(np.clip(values, 0, 1))] * len(CYCLES)},
        {"kind": "curve", "x": coupling, "y": {"label": "stored energy $E/N$", "low": 0, "high": 1.02, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": exact},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(COUPLINGS), "frames": [rounded(row) for row in values]}]}]})
