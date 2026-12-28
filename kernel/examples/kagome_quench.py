"""Heisenberg antiferromagnets on a kagome and on a triangular lattice. Every triangle starts with its three spins at 120 degrees to each other, the
best that classical spins can do. How fast is this order lost?"""
from math import cos, pi, sin

import pathtube as pt


def order(lattice, third, duration, time_step=None):
    """The spin in the middle along the direction in which it started. `third` is 0, 1 or 2 for every site, different within every triangle."""
    qubits, angles = pt.Qubits(lattice), [2 * pi / 3 * third(*lattice.position(site)) for site in range(len(lattice))]
    paulis, middle = (qubits.pauli_x, qubits.pauli_y, qubits.pauli_z), lattice.center
    hamiltonian = sum(pauli[i] * pauli[j] for pauli in paulis for i, j in lattice.bonds) / 4
    state = qubits.product_state([[cos(angle / 2), sin(angle / 2)] for angle in angles])
    observable = cos(angles[middle]) * qubits.pauli_z[middle] + sin(angles[middle]) * qubits.pauli_x[middle]
    return pt.expectation(observable, state, pt.time_evolution(hamiltonian, duration, time_step))


def kagome(rows, columns):
    return pt.KagomeLattice(rows, columns), lambda row, column, corner: corner


def triangular(rows, columns):
    return pt.TriangularLattice(rows, columns), lambda row, column: (column + 2 * (row % 2)) % 3


if __name__ == "__main__":
    for name, (lattice, third) in (("kagome", kagome(6, 6)), ("triangular", triangular(9, 9))):
        results = [order(lattice, third, time).compute(target_error=0.03) for time in (0.2, 0.4, 0.6, 0.8)]
        print(f"{name:10s} {len(lattice)} sites: ", "   ".join(f"{result.value:.3f} +- {result.estimated_error:.3f}" for result in results))
