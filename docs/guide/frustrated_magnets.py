# /// script
# dependencies = ["pathtube"]
# ///
"""Neighbouring spins of an antiferromagnet prefer opposite directions, which is possible for two spins but not for the three spins of a triangle. Classical
spins choose angles of 120 degrees. Quantum fluctuations weaken this order, and on the kagome lattice the spins may never order at all. This program starts with
the classical arrangement on a kagome and on a triangular lattice and computes how fast it is lost."""
from math import cos, pi, sin

import pathtube as pt


def problem(lattice, third, time):
    """The order in the middle. `third` gives the place of a site in its triangle: 0, 1 or 2."""
    qubits, middle = pt.Qubits(lattice), lattice.center
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    angles = [2 * pi / 3 * third(*lattice.position(site)) for site in range(len(lattice))]

    hamiltonian = sum(x[i] * x[j] + y[i] * y[j] + z[i] * z[j] for i, j in lattice.bonds) / 4
    start = qubits.product_state([[cos(angle / 2), sin(angle / 2)] for angle in angles])
    order = cos(angles[middle]) * z[middle] + sin(angles[middle]) * x[middle]
    return pt.expectation(order, start, pt.time_evolution(hamiltonian, time))


def kagome(time):
    return problem(pt.KagomeLattice(6, 6), lambda row, column, corner: corner, time)


def triangular(time):
    return problem(pt.TriangularLattice(9, 9),
                   lambda row, column: (column + 2 * (row % 2)) % 3, time)


if __name__ == "__main__":
    print("time    kagome                triangular")
    for time in (0.25, 0.5, 0.75):
        first, second = (lattice(time).compute(target_error=0.01) for lattice in (kagome, triangular))
        print(f"{time:.2f}    {first.value:.4f} ± {first.estimated_error:.4f}       "
              f"{second.value:.4f} ± {second.estimated_error:.4f}")
