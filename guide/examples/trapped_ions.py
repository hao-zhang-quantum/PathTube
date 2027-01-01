# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Long-range interacting ions"
# level = "landmark"
# summary = "Correlations that spread through a chain of trapped ions, with couplings that decrease as a power of the distance."
# find = "couplings between all pairs, a power law, or the XY model"
# system = "trapped ions"
# lattice = "all pairs"
# evolution = "constant Hamiltonian"
# observable = "correlation"
# reference = "exact formula"
# size = "11 ions"
# caption = '(a) Correlation of the first ion with every other one. (b) The correlation of the first and the sixth ion. The smaller the exponent $\alpha$, the sooner distant ions are correlated.'
# paper = "P. Richerme et al., Non-local propagation of correlations in quantum systems with long-range interactions, Nature 511, 198 (2014)"
# paper_url = "https://doi.org/10.1038/nature13450"
# ///
"""If only neighbours interact, a signal travels through a quantum system with a limited speed, much like light. Ions in a trap interact over
long distances, and in 2014 two experiments followed how correlations spread there. This program computes the correlations in a chain of 11 ions with the
four power laws of one of these experiments."""

# %% Model
# Lasers couple all ions to each other. The coupling decreases with the distance as a power $\alpha$, which the experiment can choose:
#
#     H = \sum_{i<j} J_{ij} X_i X_j, \qquad J_{ij} = \frac{J}{|i-j|^\alpha}
#
# All ions start in the lower state $|1\rangle$ along z.

# %% Observable
# The measured value is the connected correlation of two ions. It is zero at the beginning, because the ions are independent of each other then:
#
#     C_{ij}(t) = \langle Z_i Z_j \rangle - \langle Z_i \rangle \langle Z_j \rangle

# %% Program
import numpy as np
import pathtube as pt

IONS, COUPLING = 11, 1.0
EXPONENTS = (0.63, 0.83, 1.00, 1.19)                    # the values of the experiment

qubits = pt.Qubits(IONS)
x, z = qubits.pauli_x, qubits.pauli_z
start = qubits.computational_basis_state([1] * IONS)


def strength(i, j, exponent):
    return COUPLING / abs(i - j) ** exponent if i != j else 0.0


def hamiltonian(exponent):
    return sum(strength(i, j, exponent) * x[i] * x[j] for j in range(IONS) for i in range(j))


def correlation(i, j, exponent, time):
    evolution = pt.time_evolution(hamiltonian(exponent), time)
    values = [pt.expectation(observable, start, evolution).compute().value
              for observable in (z[i] * z[j], z[i], z[j])]
    return values[0] - values[1] * values[2]


def exact(i, j, exponent, time):
    others = [k for k in range(IONS) if k not in (i, j)]
    first = np.array([strength(i, k, exponent) for k in others])
    second = np.array([strength(j, k, exponent) for k in others])
    together = (np.prod(np.cos(2 * (first + second) * time))
                + np.prod(np.cos(2 * (first - second) * time))) / 2
    alone = np.prod(np.cos(2 * first * time)) * np.prod(np.cos(2 * second * time))
    return together - alone * np.cos(2 * strength(i, j, exponent) * time) ** 2


if __name__ == "__main__":
    print("exponent   ions     J t = 0.1   exact       J t = 0.3   exact")
    for exponent in EXPONENTS:
        for other in (1, 5, 10):
            row = [function(0, other, exponent, time) for time in (0.1, 0.3)
                   for function in (correlation, exact)]
            print(f"{exponent:.2f}       1, {other + 1:<2}"
                  + "".join(f"   {value:+.6f}" for value in row))

# %% Check
# The exact column is Eq. (4) of the paper. All terms of the Hamiltonian commute, so that every ion turns by an angle that depends only on the states of the others, and the
# correlation becomes a product of cosines. PathTube does not use this and follows the state of the 11 ions. The two share only the couplings.
#
# At $Jt = 0.1$ the correlation of the two ends is about 15 times larger for $\alpha = 0.63$ than for $\alpha = 1.19$.
# The nearest neighbours hardly notice the difference.

# %% Change: The XY model
# The experiment also used couplings in two directions. Their terms do not commute, and the formula does not apply any more.
# - def hamiltonian(exponent):
# -     return sum(strength(i, j, exponent) * x[i] * x[j] for j in range(IONS) for i in range(j))
# + def hamiltonian(exponent):
# +     return sum(strength(i, j, exponent) * (x[i] * x[j] + z[i] * z[j]) / 2
# +                for j in range(IONS) for i in range(j))

# %% Change: A single excited ion
# P. Jurcevic et al., Nature 511, 202 (2014), excited one ion in a chain of 15 and followed the excitation. It moves like one particle that can hop between all sites, so
# the exact value comes from a matrix with 15 rows. The last column is the probability of finding it on the ion itself, its neighbour, or the end of the chain.
# - IONS, COUPLING = 11, 1.0
# - EXPONENTS = (0.63, 0.83, 1.00, 1.19)                    # the values of the experiment
# + IONS, COUPLING = 15, 1.0
# + EXPONENTS = (0.75, 1.07, 1.41)
# - x, z = qubits.pauli_x, qubits.pauli_z
# - start = qubits.computational_basis_state([1] * IONS)
# + x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
# + start = qubits.computational_basis_state([int(ion == IONS // 2) for ion in range(IONS)])
# -     return sum(strength(i, j, exponent) * x[i] * x[j] for j in range(IONS) for i in range(j))
# +     return sum(strength(i, j, exponent) * (x[i] * x[j] + y[i] * y[j]) / 2
# +                for j in range(IONS) for i in range(j))
# -     print("exponent   ions     J t = 0.1   exact       J t = 0.3   exact")
# +     print("exponent   ion   J t = 1    exact")
# -         for other in (1, 5, 10):
# -             row = [function(0, other, exponent, time) for time in (0.1, 0.3)
# -                    for function in (correlation, exact)]
# -             print(f"{exponent:.2f}       1, {other + 1:<2}"
# -                   + "".join(f"   {value:+.6f}" for value in row))
# +         evolution = pt.time_evolution(hamiltonian(exponent), 1.0)
# +         couplings = [[strength(i, j, exponent) for j in range(IONS)] for i in range(IONS)]
# +         levels, waves = np.linalg.eigh(couplings)
# +         wave = waves @ (np.exp(-1j * levels) * waves[IONS // 2])
# +         for ion in (7, 8, 14):
# +             result = pt.expectation((1 - z[ion]) / 2, start, evolution).compute()
# +             print(f"{exponent:.2f}       {ion + 1:<2}    {result.value:.4f}"
# +                   f"     {abs(wave[ion]) ** 2:.4f}")

# %% Test
for i, j, exponent, time in ((0, 3, 0.63, 0.5), (4, 5, 1.19, 0.25), (2, 9, 1.0, 1.0)):
    assert abs(correlation(i, j, exponent, time) - exact(i, j, exponent, time)) < 1e-6
