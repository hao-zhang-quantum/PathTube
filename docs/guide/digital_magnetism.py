# /// script
# dependencies = ["pathtube"]
# ///
"""Quantum computers imitate the continuous evolution of a magnet by many short steps. In 2026 a processor with 56 trapped ions took steps short enough to
see how an Ising magnet in two dimensions comes to thermal equilibrium. Its first steps can be computed exactly, and they are the
natural test before the longer circuits. This program does it on the same lattice with the same angles."""
import numpy as np
import pathtube as pt

ROWS, COLUMNS = 7, 8
COUPLING, FIELD, STEP = -1.0, 2.0, 0.25
COLD, WARM = -np.pi / 6, -np.pi / 6 + 2 * np.pi / 9


def site(row, column):
    return row % ROWS * COLUMNS + column % COLUMNS


places = [(row, column) for row in range(ROWS) for column in range(COLUMNS)]
torus = pt.Lattice([(site(row, column), site(row, column + 1)) for row, column in places]
                   + [(site(row, column), site(row + 1, column)) for row, column in places])
qubits = pt.Qubits(torus)
MEASURED = site(0, 0)                                   # all spins of a torus are alike


def magnetization(steps, angle):
    half = [pt.gates.rotation_x(spin, STEP * FIELD) for spin in range(len(torus))]
    couplings = [pt.gates.rotation_zz(i, j, 2 * STEP * COUPLING) for i, j in torus.bonds]
    circuit = pt.Circuit(steps * (half + couplings + half))
    start = qubits.product_state([[np.cos(angle / 2), np.sin(angle / 2)]] * len(torus))
    return pt.expectation(qubits.pauli_z[MEASURED], start, circuit)


def exact(steps, angle):
    """The same from a state vector for all spins up to `steps` bonds away."""
    near = {MEASURED}
    for _ in range(steps):
        near |= {spin for bond in torus.bonds if near & set(bond) for spin in bond}
    near = sorted(near)
    states, energy = np.arange(2 ** len(near)), 0
    spin = lambda i: 1 - 2 * (states >> near.index(i) & 1).astype("f4")
    for i, j in torus.bonds:
        if i in near and j in near:
            energy = energy + spin(i) * spin(j)
    phases = np.exp(-1j * STEP * COUPLING * energy).astype("c8")

    def turned(state, matrix):                          # the same matrix for every spin, five at once
        for first in range(0, len(near), 5):
            several = np.eye(1)
            for _ in near[first:first + 5]:
                several = np.kron(several, matrix)
            state = (several.astype("c8") @ state.reshape(len(several), -1)).T.ravel()
        return state

    cos, sin = np.cos(STEP * FIELD / 2), np.sin(STEP * FIELD / 2)
    half = np.array([[cos, -1j * sin], [-1j * sin, cos]])
    state = turned(np.eye(1, len(states), dtype="c8")[0],
                   np.array([[np.cos(angle / 2), 0], [np.sin(angle / 2), 1]]))
    for _ in range(steps):
        state = turned(phases * turned(state, half), half)
    return float(np.sum(np.abs(state) ** 2 * spin(MEASURED)))


if __name__ == "__main__":
    print("steps   qubits that matter   first angle   <Z>        exact")
    for steps in (1, 2, 3):
        for name, angle in (("cold", COLD), ("warm", WARM)):
            problem = magnetization(steps, angle)
            needed = problem.simulation_plan().active_qubits
            print(f"{steps}       {needed:<20} {name}          {problem.compute().value:.5f}    "
                  f"{exact(steps, angle):.5f}")
