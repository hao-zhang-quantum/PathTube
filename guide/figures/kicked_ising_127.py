"""Z of all 127 qubits after five steps, for 17 angles, and the published values for qubit 62."""
import numpy as np

from common import example, grid, rounded, write

program = example("kicked_ising_127")
QUBITS, STEPS, MARKED, ANGLES = program["QUBITS"], 5, 62, range(17)
PUBLISHED = [1.0, 0.995269, 0.981742, 0.959120, 0.922334, 0.862302, 0.772682, 0.655563, 0.519411, 0.375162, 0.238477, 0.129268, 0.059299, 0.023133,
             0.006919, 0.000918, 0.0]

maps, points, largest_error = [], [], 0.0
for angle in ANGLES:
    values = []
    for qubit in range(QUBITS):
        program["MEASURED"] = qubit
        result = program["magnetization"](STEPS, angle * np.pi / 32).compute(target_error=0.005)
        values.append(result.value)
        largest_error = max(largest_error, result.estimated_error)
    maps.append(grid([values]))
    points.append(values[MARKED])
    print(angle, values[MARKED], PUBLISHED[angle], min(values), flush=True)

positions, first = [], 0
for line in range(7):
    places = list(range(14) if line == 0 else range(1, 15) if line == 6 else range(15))
    positions += [(place, 2 * line) for place in places]
    if line < 6:
        positions += [(place, 2 * line + 1) for place in range(line % 2 * 2, 15, 4)]
bonds = [(int(i), int(j)) for i, j in program["eagle"]()]
assert len(positions) == QUBITS and all(abs(np.subtract(positions[i], positions[j])).sum() == 1 for i, j in bonds)
write("kicked_ising_127", {
    "control": "Angle", "labels": [f"$\\theta = {angle}\\pi/32$" for angle in ANGLES], "start": 8, "error": largest_error,
    "panels": [
        {"kind": "device", "positions": positions, "bonds": bonds, "marked": MARKED,
         "value": {"label": "$\\langle Z \\rangle$", "scale": "sequential", "limit": 1, "root": False, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]}, "frames": maps},
        {"kind": "curve", "x": {"label": "angle $\\theta$ ($\\pi/32$)", "low": -0.5, "high": 16.5, "ticks": [0, 4, 8, 12, 16]},
         "y": {"label": "$\\langle Z_{62} \\rangle$ after five steps", "low": -0.05, "high": 1.05, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "position": list(ANGLES),
         "series": [{"name": "published", "role": "exact", "x": list(ANGLES), "values": PUBLISHED},
                    {"name": "PathTube", "role": "pathtube", "x": list(ANGLES), "values": rounded(points)}]}]})
