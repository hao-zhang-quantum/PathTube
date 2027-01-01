# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "String breaking"
# level = "recent"
# summary = "Two charges joined by a string that breaks into new pairs, in a chain of 13 trapped ions that imitates a gauge theory."
# find = "a lattice gauge theory, confinement, or a different field on every site"
# system = "trapped ions"
# lattice = "all pairs"
# evolution = "constant Hamiltonian"
# observable = "correlation"
# reference = "separate NumPy program"
# size = "13 ions"
# caption = '(a) Density of charges on every bond of the chain. Bonds 0 and 13 join it to the fixed spins outside. (b) The density on the first bond inside the string. New charges appear at the ends of the string first and spread into it.'
# paper = "A. De et al., String-breaking dynamics in a quantum simulator, Nature Physics 22, 1823 (2026)"
# paper_url = "https://doi.org/10.1038/s41567-026-03422-0"
# ///
"""Quarks cannot be separated: the energy of the string between them grows with the distance, until it breaks and new quarks appear at the ends. A chain of
trapped ions showed this process in real time for a much simpler theory with one dimension of space. This program follows the charges along the string for the
couplings of the experiment."""

# %% Model
# Charges sit between the ions. There is one wherever two neighbouring spins are opposite, and a region of spins that point down is a string of the
# electric field:
#
#     H = -\sum_{i<j} J_{ij} Z_i Z_j - \sum_i (h + \Delta h_i) Z_i - g \sum_i X_i, \qquad J_{ij} = J \, e^{-0.78 (|i-j|-1)}
#
# The field $h$ gives the string its tension, and $g$ lets charges move and appear in pairs. All 13 spins start down. The additional fields $\Delta
# h_i$ stand for an infinite chain on both sides that does not move, with one spin down next to each end and all others up, so that two charges are
# held at the ends of the string.

# %% Observable
# The measured value is the density of charges between the spins $i-1$ and $i$:
#
#     q_i = \frac{1 - \langle Z_{i-1} Z_i \rangle}{2}

# %% Program
import numpy as np
import pathtube as pt

IONS, MOTION, TENSION = 13, 1.0, 0.6                    # g and h in units of J
TIMES = (0.5, 1.0, 2.0, 4.0)

strength = np.exp(-0.78 * (np.arange(200) - 1))         # J_r for the distance r, up to very far ions
strength[0] = 0


def field_of_one_side(distance):
    """From the ions that do not move: the nearest one is down, all others are up."""
    return strength[distance + 1:].sum() - strength[distance]


fields = np.array([TENSION + field_of_one_side(ion + 1) + field_of_one_side(IONS - ion)
                   for ion in range(IONS)])
first_state = [1] * IONS

qubits = pt.Qubits(IONS)
x, z = qubits.pauli_x, qubits.pauli_z
hamiltonian = (-sum(strength[j - i] * z[i] * z[j] for j in range(IONS) for i in range(j))
               - sum(field * spin for field, spin in zip(fields, z)) - MOTION * sum(x))


def charge(bond, time):
    """The density between the ions `bond - 1` and `bond`."""
    evolution = pt.time_evolution(hamiltonian, time)
    start = qubits.computational_basis_state(first_state)
    charge = (1 - z[bond - 1] * z[bond]) / 2
    return pt.expectation(charge, start, evolution).compute(target_error=0.002)


def exact(bonds, time, steps_per_time=10):
    """The same from the power series of the evolution, for all 8192 states."""
    states = np.arange(2 ** IONS)
    spins = np.array([1 - 2 * (states >> ion & 1) for ion in range(IONS)])
    energy = -fields @ spins
    for i in range(IONS):
        for j in range(i):
            energy = energy - strength[i - j] * spins[i] * spins[j]
    state = np.zeros(len(states), complex)
    state[sum(value << ion for ion, value in enumerate(first_state))] = 1
    steps = round(steps_per_time * time)
    for _ in range(steps):
        term = state
        for order in range(1, 40):
            flipped = sum(term[states ^ (1 << ion)] for ion in range(IONS))
            term = -1j * time / steps / order * (energy * term - MOTION * flipped)
            state = state + term
    weights = np.abs(state) ** 2
    return [weights @ (1 - spins[bond - 1] * spins[bond]) / 2 for bond in bonds]


if __name__ == "__main__":
    print("time    bond 1    exact     bond 3    exact     bond 6    exact")
    for time in TIMES:
        row = [value for bond, reference in zip((1, 3, 6), exact((1, 3, 6), time))
               for value in (charge(bond, time).value, reference)]
        print(f"{time:.1f}/J   " + "    ".join(f"{value:.4f}" for value in row))

# %% Check
# The exact column adds up the power series of $e^{-iHt}$ for the 8192 states of the chain in ten pieces per unit of time. It has no time step in the sense of PathTube,
# which divides the Hamiltonian into gates, and shares the couplings and fields with it.
#
# Among the three bonds of the table, the density is highest close to the end of the string (bond 1) up to $Jt = 1$, and in its middle (bond 6) at $Jt = 4$. This is the mechanism that the paper reports: pairs of
# charges appear at the ends and spread from there.

# %% Change: A single charge
# In the first part of the experiment the left half of the chain points up and the right half down, and the ions outside continue this. One charge sits in
# the middle. The tension holds it back, and it swings with the period $\pi/h$, which is 7.85 here. The program prints the density at the first position, which is large again after one
# period.
# - IONS, MOTION, TENSION = 13, 1.0, 0.6                    # g and h in units of J
# - TIMES = (0.5, 1.0, 2.0, 4.0)
# + IONS, MOTION, TENSION = 13, 0.3, 0.4
# + TIMES = (2.0, 3.93, 6.0, 7.85)
# - fields = np.array([TENSION + field_of_one_side(ion + 1) + field_of_one_side(IONS - ion)
# -                    for ion in range(IONS)])
# - first_state = [1] * IONS
# + fields = np.array([TENSION + strength[ion + 1:].sum() - strength[IONS - ion:].sum()
# +                    for ion in range(IONS)])
# + first_state = [0] * 6 + [1] * 7
# -     print("time    bond 1    exact     bond 3    exact     bond 6    exact")
# +     print("time     bond 6    exact     bond 7    exact")
# -         row = [value for bond, reference in zip((1, 3, 6), exact((1, 3, 6), time))
# +         row = [value for bond, reference in zip((6, 7), exact((6, 7), time))
# -         print(f"{time:.1f}/J   " + "    ".join(f"{value:.4f}" for value in row))
# +         print(f"{time:.2f}/J   " + "    ".join(f"{value:.4f}" for value in row))

# %% Change: No tension
# Without the field $h$ the string costs nothing, and the new charges stay at its ends.
# - IONS, MOTION, TENSION = 13, 1.0, 0.6                    # g and h in units of J
# + IONS, MOTION, TENSION = 13, 1.0, 0.0

# %% Test
for time in (1.5, 3.0):
    for bond, reference in zip((1, 4, 12), exact((1, 4, 12), time)):
        result = charge(bond, time)
        assert abs(result.value - reference) <= result.estimated_error
