# /// script
# dependencies = ["pathtube"]
# ///
"""The simplest topological insulator is a chain whose bonds are alternately weak and strong. If it ends with a weak bond, there is a state at the end whose
energy lies in the middle of the gap, and a particle that is placed there remains. If it ends with a strong bond, the state is missing and the particle
leaves. This program computes the probability that the particle is still at the end."""
import numpy as np
import pathtube as pt

SITES, END = 40, 0

qubits = pt.Qubits(pt.Chain(SITES))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
at_the_end = qubits.computational_basis_state([int(site == END) for site in range(SITES)])


def bonds(v, w):
    """The strength of every bond, from the end on."""
    return [v if site % 2 == 0 else w for site in range(SITES - 1)]


def remains(v, w, time):
    """The probability that the particle is still at the end."""
    hamiltonian = -sum(strength / 2 * (x[i] * x[i + 1] + y[i] * y[i + 1])
                       for i, strength in enumerate(bonds(v, w)))
    evolution = pt.time_evolution(hamiltonian, time)
    return pt.expectation((1 - z[END]) / 2, at_the_end, evolution).compute(target_error=1e-3)


def exact(v, w, time):
    """The same from a matrix with one row for every site."""
    matrix = -np.diag(bonds(v, w), 1) - np.diag(bonds(v, w), -1)
    energies, states = np.linalg.eigh(matrix)
    return abs(np.sum(states[END] ** 2 * np.exp(-1j * energies * time))) ** 2


if __name__ == "__main__":
    print("v     w     time   remains   estimated error   exact")
    for v, w in ((0.5, 1.0), (1.0, 1.0), (1.0, 0.5)):
        for time in (2.0, 10.0, 20.0):
            result = remains(v, w, time)
            print(f"{v:.1f}   {w:.1f}   {time:4.0f}   {result.value:.5f}   "
                  f"{result.estimated_error:.0e}             {exact(v, w, time):.5f}")
