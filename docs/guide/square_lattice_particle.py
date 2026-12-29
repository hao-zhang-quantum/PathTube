# /// script
# dependencies = ["pathtube"]
# ///
"""A particle that is known to be on one site has no definite momentum, and therefore moves in all directions at once. Its probability does not spread like a
drop of ink. A wave runs outwards with a sharp front, and it interferes with itself as soon as it returns from the walls. This program follows one particle
on a square lattice of 7 by 7 sites."""
import numpy as np
import pathtube as pt

SIDE, HOPPING = 7, 1.0
MIDDLE = SIDE // 2

lattice = pt.SquareLattice(SIDE, SIDE)
qubits = pt.Qubits(lattice)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z

hamiltonian = -HOPPING / 2 * sum(x[i] * x[j] + y[i] * y[j] for i, j in lattice.bonds)
one_particle = qubits.computational_basis_state(
    [int(site == lattice.site(MIDDLE, MIDDLE)) for site in range(SIDE ** 2)])


def probability(row, column, time):
    """Of finding the particle on this site."""
    evolution = pt.time_evolution(hamiltonian, time)
    occupation = (1 - z[row, column]) / 2
    return pt.expectation(occupation, one_particle, evolution).compute(target_error=1e-4)


def exact(row, column, time):
    """The standing waves of a box in both directions."""
    waves = np.arange(1, SIDE + 1) * np.pi / (SIDE + 1)

    def amplitude(place):
        shape = np.sin(waves * (MIDDLE + 1)) * np.sin(waves * (place + 1))
        return 2 / (SIDE + 1) * np.sum(shape * np.exp(2j * HOPPING * np.cos(waves) * time))

    return abs(amplitude(row) * amplitude(column)) ** 2


if __name__ == "__main__":
    print("time   site     PathTube    estimated error   exact")
    for time in (0.5, 1.0, 2.0, 4.0):
        for site in ((3, 3), (3, 4), (4, 4)):
            result = probability(*site, time)
            print(f"{time:.1f}    {site}   {result.value:.6f}    {result.estimated_error:.0e}"
                  f"             {exact(*site, time):.6f}")
