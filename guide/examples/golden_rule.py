# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Decay and the golden rule"
# level = "basics"
# summary = "A level that is weakly coupled to many others decays exponentially, at the rate of Fermi's golden rule."
# find = "spontaneous emission, a level coupled to a continuum or to a bath, or a decay rate"
# system = "one particle on a lattice"
# lattice = "star"
# evolution = "constant Hamiltonian"
# observable = "single site"
# reference = "exact formula"
# size = "1 level and 61 modes"
# caption = '(a) Probability that the level is still occupied, for the coupling $g$, with the exponential decay of the golden rule. (b) Probability of finding the energy in each mode at time 28, with the Lorentzian line.'
# ///
"""An excited atom is coupled to many modes of the electromagnetic field, and each coupling is weak. Together they make the atom decay, and the
probability of finding it excited falls exponentially. Fermi's golden rule gives the rate. This program follows one atom and 61 modes."""

# %% Model
# The level has the energy 0. The modes have the energies $\omega_k$ at equal distances $\delta$, from $-6$ to $6$, and all of them have the same coupling $g$:
#
#     H = \sum_k \omega_k \, a^\dagger_k a_k + g \sum_k \left( a^\dagger_k b + b^\dagger a_k \right)
#
# The golden rule needs the density of the modes, which is $1/\delta$, and gives the rate
#
#     \Gamma = 2\pi \frac{g^2}{\delta}
#
# The level and each mode become one qubit, $|1\rangle$ if the excitation is there. The coupling is a hop $(XX + YY)/2$ between the level and a mode. There is always one
# excitation, so PathTube follows 62 configurations and not $2^{62}$.

# %% Observable
# The measured value is the probability that the level is still excited at the time $t$. The golden rule predicts that it decays exponentially:
#
#     P(t) = \langle b^\dagger b \rangle = \frac{1 - \langle Z_0 \rangle}{2} \approx e^{-\Gamma t}

# %% Program
import numpy as np
import pathtube as pt

MODES, SPACING, COUPLING = 61, 0.2, 0.1
LEVEL_ENERGY = 0.0
RATE = 2 * np.pi * COUPLING ** 2 / SPACING
energies = SPACING * (np.arange(MODES) - MODES // 2)

qubits = pt.Qubits(MODES + 1)                                            # qubit 0 is the level
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
excited = [(1 - z[site]) / 2 for site in range(MODES + 1)]
start = qubits.computational_basis_state([1] + [0] * MODES)

hamiltonian = (
    LEVEL_ENERGY * excited[0] + sum(energies[k] * excited[k + 1] for k in range(MODES))
    + COUPLING / 2 * sum(x[0] * x[k + 1] + y[0] * y[k + 1] for k in range(MODES)))


def probability(site, time):
    """Of finding the excitation in the level (site 0) or in the mode with the number site - 1."""
    evolution = pt.time_evolution(hamiltonian, time)
    return pt.expectation(excited[site], start, evolution).compute(target_error=1e-3).value


def exact(site, time):
    """From the eigenvectors of the Hamiltonian as a matrix."""
    matrix = np.diag(np.append(LEVEL_ENERGY, energies))
    matrix[0, 1:] = matrix[1:, 0] = COUPLING
    levels, states = np.linalg.eigh(matrix)
    return abs(states[site] @ (np.exp(-1j * levels * time) * states[0])) ** 2


if __name__ == "__main__":
    print(f"rate of the golden rule {RATE:.4f}")
    print("time    PathTube   golden rule   exact")
    for time in (0.0, 1.0, 2.0, 5.0, 10.0, 15.0):
        print(f"{time:4.1f}    {probability(0, time):.4f}     {np.exp(-RATE * time):.4f}        {exact(0, time):.4f}")

# %% Check
# The column of the golden rule is $e^{-\Gamma t}$ and contains no free parameter. It holds for a level in an infinite continuum. The modes of this program end
# at the energies $\pm 6$, which makes the decay start a little later and explains the differences of up to 0.02 in the table.
#
# The exact column has the same 61 modes. It uses the matrix of the Hamiltonian for one excitation, and shares no qubits and no time steps with the program.

# %% Change: Energies of the emitted light
# After the decay the excitation is in the modes near the energy of the level. Their probabilities follow a Lorentzian line of the width $\Gamma$, so a short life
# means an uncertain energy.
# - if __name__ == "__main__":
# + if __name__ == "__main__":
# +     print("energy   PathTube   Lorentzian")
# +     for site in (31, 32, 33, 35, 41):
# +         line = COUPLING ** 2 / (energies[site - 1] ** 2 + RATE ** 2 / 4)
# +         print(f"{energies[site - 1]:.1f}      {probability(site, 25.0):.4f}     {line:.4f}")
# +     print()

# %% Change: Return after a long time
# Modes at equal distances are in phase again after the time $2\pi/\delta = 31.4$, and the excitation comes back to the level. In a real continuum this time
# is infinite.
# -     for time in (0.0, 1.0, 2.0, 5.0, 10.0, 15.0):
# +     for time in (20.0, 30.0, 32.0, 34.0, 36.0, 40.0):

# %% Change: Level outside the band
# At the energy 7 there are no modes, and the level can no longer give its energy away. The golden rule now has the density 0, so the level stays occupied
# except for a small oscillation.
# - LEVEL_ENERGY = 0.0
# - RATE = 2 * np.pi * COUPLING ** 2 / SPACING
# + LEVEL_ENERGY = 7.0
# + RATE = 0.0

# %% Test
for site, time in ((0, 0.5), (0, 7.0), (0, 33.0), (31, 20.0), (36, 9.0)):
    assert abs(probability(site, time) - exact(site, time)) < 1e-3
assert max(abs(exact(0, time) - np.exp(-RATE * time)) for time in np.linspace(0, 25, 200)) < 0.05
