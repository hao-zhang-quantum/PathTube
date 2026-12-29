# /// script
# dependencies = ["pathtube"]
# ///
"""A crystal with impurities can become an insulator, even if the electrons have more than enough energy to pass over every obstacle. The waves that are
scattered at random places interfere, and the particle stays near the place where it started, as Anderson predicted in 1958. This program releases a particle in
the middle of a chain with random site energies and computes how far it gets."""
import numpy as np
import pathtube as pt

SITES, HOPPING, SEED = 61, 1.0, 4
START = SITES // 2

qubits = pt.Qubits(pt.Chain(SITES))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]
hopping = -HOPPING / 2 * sum(x[i] * x[j] + y[i] * y[j] for i, j in qubits.lattice.bonds)
one_particle = qubits.computational_basis_state(
    [int(site == START) for site in range(SITES)])
squared_distance = (np.arange(SITES) - START) ** 2


def energies(disorder):
    return disorder * (np.random.default_rng(SEED).random(SITES) - 0.5)


def width(disorder, time):
    """The width of the distribution and its estimated error."""
    potential = sum(energy * n for energy, n in zip(energies(disorder), occupation))
    spread = sum(int(square) * n for square, n in zip(squared_distance, occupation))
    evolution = pt.time_evolution(hopping + potential, time)
    result = pt.expectation(spread, one_particle, evolution).compute(target_error=0.01)
    return np.sqrt(result.value), result.estimated_error / (2 * np.sqrt(result.value))


def exact(disorder, time):
    """The same from the eigenvectors of a matrix with one row for every site."""
    neighbours = np.diag(np.ones(SITES - 1), 1)
    matrix = np.diag(energies(disorder)) - HOPPING * (neighbours + neighbours.T)
    levels, waves = np.linalg.eigh(matrix)
    amplitudes = waves @ (np.exp(-1j * levels * time) * waves[START])
    return np.sqrt(squared_distance @ abs(amplitudes) ** 2)


if __name__ == "__main__":
    print("disorder   time     width    estimated error   exact")
    for disorder in (0.0, 2.0, 5.0):
        for time in (5.0, 10.0):
            value, error = width(disorder, time)
            print(f"W = {disorder:g} J    {time:4.0f}/J   {value:7.4f}   {error:.4f}            "
                  f"{exact(disorder, time):7.4f}")
