# /// script
# dependencies = ["pathtube"]
# ///
"""A flipped spin in a ferromagnet does not stay where it is. It moves through the crystal as a wave, a magnon. Two flipped spins next to each other have a lower
energy than two separate ones, so they attract each other, and a part of the wave remains together as a bound pair that moves more slowly. This program follows two
magnons and computes the probability that they are still neighbours."""
import numpy as np
import pathtube as pt

SPINS, COUPLING = 41, 1.0
FIRST = SPINS // 2                          # the flipped spins are FIRST and FIRST + 1

qubits = pt.Qubits(pt.Chain(SPINS))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
bonds = qubits.lattice.bonds
two_flipped = qubits.computational_basis_state(
    [int(spin in (FIRST, FIRST + 1)) for spin in range(SPINS)])


def hamiltonian(anisotropy):
    return -COUPLING / 4 * sum(x[i] * x[j] + y[i] * y[j] + anisotropy * z[i] * z[j] for i, j in bonds)


def together(anisotropy, time):
    """The probability that the flipped spins are neighbours."""
    neighbours = sum((1 - z[i]) * (1 - z[j]) for i, j in bonds) / 4
    evolution = pt.time_evolution(hamiltonian(anisotropy), time)
    return pt.expectation(neighbours, two_flipped, evolution).compute(target_error=1e-3)


def exact(anisotropy, time):
    """The same from a matrix with one row for every pair of places i < j."""
    pairs = [(i, j) for i in range(SPINS) for j in range(i + 1, SPINS)]
    number = {pair: row for row, pair in enumerate(pairs)}
    matrix = np.zeros((len(pairs), len(pairs)))
    for (i, j), row in number.items():
        # A bond with two unequal spins costs J Δ / 2
        unequal = sum((left in (i, j)) != (left + 1 in (i, j)) for left in range(SPINS - 1))
        matrix[row, row] = COUPLING * anisotropy * unequal / 2
        for moved in ((i + 1, j), (i, j + 1)):
            if moved in number:
                matrix[row, number[moved]] = matrix[number[moved], row] = -COUPLING / 2
    energies, vectors = np.linalg.eigh(matrix)
    state = vectors @ (np.exp(-1j * energies * time) * vectors[number[FIRST, FIRST + 1]])
    return sum(abs(state[row]) ** 2 for (i, j), row in number.items() if j == i + 1)


if __name__ == "__main__":
    print("anisotropy   time     together   estimated error   exact")
    for anisotropy in (0.0, 1.0, 2.0):
        for time in (2.0, 5.0, 10.0):
            result = together(anisotropy, time)
            print(f"Δ = {anisotropy:g}        {time:4.0f}/J   {result.value:.5f}    "
                  f"{result.estimated_error:.0e}             {exact(anisotropy, time):.5f}")
