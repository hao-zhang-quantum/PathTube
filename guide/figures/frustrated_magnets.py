"""Order of every spin of the kagome lattice at several times, and the order in the middle of both lattices with a cluster that is solved exactly."""
import numpy as np

from common import example, grid, rounded, write

TIMES, INNER, RELIABLE = np.linspace(0, 1, 11), 5, 9                # the cluster stands for the lattice up to t = 0.8

program = example("frustrated_magnets")
pt, cos, sin, pi = program["pt"], program["cos"], program["sin"], program["pi"]


def series(lattice, third, sites, times):
    """The order of these spins at all times, and its estimated error."""
    qubits, angles = pt.Qubits(lattice), [2 * pi / 3 * third(*lattice.position(site)) for site in range(len(lattice))]
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    evolution = pt.time_evolution(sum(x[i] * x[j] + y[i] * y[j] + z[i] * z[j] for i, j in lattice.bonds) / 4, times[-1], time_step=TIMES[1] / INNER)
    start = qubits.product_state([[cos(angle / 2), sin(angle / 2)] for angle in angles])
    found = [pt.expectation(cos(angles[site]) * z[site] + sin(angles[site]) * x[site], start, evolution).time_series(target_error=0.01) for site in sites]
    return np.array([one.values[::INNER] for one in found]), np.array([one.estimated_errors[::INNER] for one in found])


kagome, triangular = pt.KagomeLattice(6, 6), pt.TriangularLattice(9, 9)
corner = lambda row, column, corner: corner
values, errors = series(kagome, corner, range(len(kagome)), TIMES)
middle = kagome.center
print("kagome", values[middle], errors.max(), flush=True)
second, second_errors = series(triangular, lambda row, column: (column + 2 * (row % 2)) % 3, [triangular.center], TIMES[:RELIABLE])
print("triangular", second[0], second_errors[0], flush=True)
reference = [1.0] + program["cluster"](kagome, corner, 19, TIMES[1:RELIABLE])
print("cluster", reference, "largest deviation", abs(values[middle][:RELIABLE] - reference).max(), flush=True)

places = [kagome.position(site) for site in range(len(kagome))]
shown = second_errors[0] <= 0.02
write("frustrated_magnets", {
    "control": "Time", "labels": [f"$Jt = {time:.1f}$" for time in TIMES], "start": 5, "error": max(errors.max(), second_errors[0][shown].max()),
    "panels": [
        {"kind": "device", "positions": [[4 * column + 2 * row + corner, 11 - 2 * row - (corner == 1)] for row, column, corner in places],
         "bonds": [list(bond) for bond in kagome.bonds], "marked": middle,
         "value": {"label": "order $m_i(t)$", "scale": "sequential", "limit": 1, "root": False, "ticks": [0, 0.25, 0.5, 0.75, 1]}, "frames": [grid([row]) for row in values.T]},
        {"kind": "curve", "x": {"label": "time $Jt$", "low": 0, "high": 1.05, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "y": {"label": "order in the middle", "low": 0, "high": 1.02, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]}, "position": rounded(TIMES),
         "series": [{"name": "kagome, exact (19 spins)", "role": "exact", "x": rounded(TIMES[:RELIABLE]), "values": rounded(reference)},
                    {"name": "triangular", "role": "other", "x": rounded(TIMES[:RELIABLE][shown]), "values": rounded(second[0][shown])},
                    {"name": "kagome", "role": "pathtube", "x": rounded(TIMES), "values": rounded(values[middle])}]}]})
