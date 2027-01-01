# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Two magnons and their bound state"
# level = "advanced"
# summary = "Two neighbouring flipped spins in a ferromagnet separate, or travel together as a pair."
# find = "a few flipped spins or particles that attract each other"
# system = "interacting spins"
# lattice = "chain"
# evolution = "constant Hamiltonian"
# observable = "correlation"
# reference = "matrix diagonalization"
# size = "41 spins"
# caption = '(a) Probability that a spin is flipped, for an anisotropy $\Delta$. The two flipped spins start next to each other in the middle. The colours follow the square root. (b) The probability that the two flipped spins are still neighbours.'
# ///
"""A flipped spin in a ferromagnet does not stay where it is. It moves through the crystal as a wave, a magnon. Two flipped spins next to each other have a lower
energy than two separate ones, so they attract each other, and a part of the wave remains together as a bound pair that moves more slowly. This program follows two
magnons and computes the probability that they are still neighbours."""

# %% Model
# The spins form a ferromagnetic chain with an anisotropy $\Delta$:
#
#     H = -J \sum_i \left( S^x_i S^x_{i+1} + S^y_i S^y_{i+1} + \Delta \, S^z_i S^z_{i+1} \right)
#
# The spin operators are half of the Pauli matrices, which gives the factor $1/4$ in the program. All spins point up except for two in the middle. The
# number of flipped spins does not change. The first two terms let each of them hop with amplitude $J/2$, and the last one attracts neighbours with
# the energy $J\Delta$.

# %% Observable
# A spin is flipped with the probability $(1 - \langle Z_i \rangle)/2$, and the two flipped spins are neighbours with the probability
#
#     P = \sum_i \frac{\langle (1 - Z_i)(1 - Z_{i+1}) \rangle}{4}

# %% Program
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

# %% Check
# Two flipped spins on 41 sites have 820 arrangements, and NumPy diagonalizes the matrix. It shares the Hamiltonian with the program, but not the qubits or the time
# steps. All nine values agree with it to within the estimated error.
#
# A limit is known in closed form. Two magnons with total momentum $K$ have a bound state if $|\cos(K/2)| < \Delta$, and the pair at the beginning
# overlaps with it with the weight $1 - \cos^2(K/2)/\Delta^2$. In an infinite chain only the bound part stays together, which leaves
#
#     P(t \to \infty) = \int \frac{dK}{2\pi} \left( 1 - \frac{\cos^2(K/2)}{\Delta^2} \right)^2 = 1 - \frac{1}{\Delta^2} + \frac{3}{8 \Delta^4} \qquad (\Delta \ge 1)
#
# This is $3/8$ at $\Delta = 1$ and 0.773 at $\Delta = 2$. In 2013 an experiment with cold atoms observed the bound pairs at $\Delta \approx 1$ and their slower motion.

# %% Change: Two dimensions
# On a square lattice the same Hamiltonian keeps the pair together with other probabilities, because every spin has four neighbours. The matrix is built from the
# places on a chain, so the exact column shows nan.
# - SPINS, COUPLING = 41, 1.0
# - FIRST = SPINS // 2                          # the flipped spins are FIRST and FIRST + 1
# + SPINS, COUPLING = 49, 1.0
# + FIRST = 3 * 7 + 3                           # the flipped spins are FIRST and FIRST + 1
# - qubits = pt.Qubits(pt.Chain(SPINS))
# + qubits = pt.Qubits(pt.SquareLattice(7, 7))
# -     return sum(abs(state[row]) ** 2 for (i, j), row in number.items() if j == i + 1)
# +     return float("nan")
# -         for time in (2.0, 5.0, 10.0):
# +         for time in (1.0, 2.0, 5.0):

# %% Change: Three magnons
# A third flipped spin joins the pair. The sum over bonds now counts two pairs of neighbours at the beginning, and an attraction that is strong enough keeps
# all three together. The exact column is for two.
# -     [int(spin in (FIRST, FIRST + 1)) for spin in range(SPINS)])
# +     [int(spin in (FIRST - 1, FIRST, FIRST + 1)) for spin in range(SPINS)])

# %% Test
for anisotropy, time in ((0.5, 3.0), (1.5, 8.0)):
    result = together(anisotropy, time)
    assert abs(result.value - exact(anisotropy, time)) <= result.estimated_error
