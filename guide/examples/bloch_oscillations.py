# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Bloch oscillations"
# level = "basics"
# summary = "An electron in a crystal under a constant force returns to its starting site once per period."
# find = "one particle that hops on a chain in a static force, or a tilted lattice"
# system = "one particle on a lattice"
# lattice = "chain"
# evolution = "constant Hamiltonian"
# observable = "single site"
# reference = "exact formula"
# size = "41 sites"
# caption = '(a) Probability of finding the electron on each site, for a force $F$. The colours follow the square root of the probability. (b) Probability of finding it on the site where it started.'
# ///
"""A constant force does not carry an electron through a perfect crystal. The electron spreads over a few sites, turns around, and is back where it
started after one period. This program computes the probability of finding it on each site, for one electron on a chain of 41 sites."""

# %% Model
# The electron hops between neighbouring sites with amplitude $J$, and the force $F$ adds an energy that grows linearly along the chain:
#
#     H = -J \sum_n \left( c^\dagger_n c_{n+1} + \mathrm{h.c.} \right) + F \sum_n n \, c^\dagger_n c_n
#
# The lattice spacing, the charge and $\hbar$ are 1. The period is $T = 2\pi / F$.
#
# Every site becomes one qubit, $|1\rangle$ with the electron and $|0\rangle$ without. Hopping between two sites is $(XX + YY)/2$. The number of
# electrons does not change, so PathTube follows 41 configurations and not $2^{41}$.

# %% Observable
# The measured value is the probability of finding the electron on the site $n$ at the time $t$:
#
#     P_n(t) = \langle c^\dagger_n c_n \rangle = \frac{1 - \langle Z_n \rangle}{2}

# %% Program
import numpy as np
import pathtube as pt

SITES, HOPPING, FORCE = 41, 1.0, 1.0
START = SITES // 2
PERIOD = 2 * np.pi / FORCE

qubits = pt.Qubits(pt.Chain(SITES))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]

hopping = -HOPPING / 2 * sum(x[i] * x[j] + y[i] * y[j] for i, j in qubits.lattice.bonds)
force = FORCE * sum((site - START) * occupation[site] for site in range(SITES))
one_electron = qubits.computational_basis_state(
    [int(site == START) for site in range(SITES)])


def probability(site, time):
    """Of finding the electron on this site."""
    evolution = pt.time_evolution(hopping + force, time)
    return pt.expectation(occupation[site], one_electron, evolution).compute(target_error=1e-4)


def exact(site, time):
    """The square of the Bessel function J_n(4 J/F sin(F t / 2)), n sites from the start."""
    angles = 2 * np.pi * np.arange(200) / 200
    argument = 4 * HOPPING / FORCE * np.sin(FORCE * time / 2)
    return np.mean(np.cos((site - START) * angles - argument * np.sin(angles))) ** 2


if __name__ == "__main__":
    print("time   site    PathTube   estimated error   exact")
    for fraction in (0.25, 0.5, 1.0):
        for distance in (0, 2, 4):
            site, time = START + distance, fraction * PERIOD
            result = probability(site, time)
            print(f"{fraction:.2f} T  {distance:+d}   {result.value:9.6f}   "
                  f"{result.estimated_error:.0e}            {exact(site, time):9.6f}")

# %% Check
# The last column is the textbook solution on an infinite chain, with the Bessel function $J_n$ for a site that is $n$ sites from the start:
#
#     P_n(t) = J_n^2 \left( \frac{4J}{F} \sin \frac{Ft}{2} \right)
#
# It shares the Hamiltonian with the program and nothing else: no qubits, no time steps, no truncation. All nine values agree with it to within the
# estimated error.
#
# The formula also says when the chain is long enough. The electron never gets much further than $4J/F$ sites from its start, and the ends of this
# chain are 20 sites away.

# %% Change: Stronger force
# Doubling the force halves both the period and the distance that the electron covers.
# - SITES, HOPPING, FORCE = 41, 1.0, 1.0
# + SITES, HOPPING, FORCE = 41, 1.0, 2.0

# %% Change: Disorder in place of the force
# Random energies on the sites keep the electron near its start as well, which is known as Anderson localization. In place of the formula, the
# exact column now uses the matrix of the Hamiltonian on 41 sites, which works for one particle in any potential.
# - force = FORCE * sum((site - START) * occupation[site] for site in range(SITES))
# + energies = np.random.default_rng(1).uniform(-3, 3, SITES)
# + force = sum(energies[site] * occupation[site] for site in range(SITES))
# -     """The square of the Bessel function J_n(4 J/F sin(F t / 2)), n sites from the start."""
# -     angles = 2 * np.pi * np.arange(200) / 200
# -     argument = 4 * HOPPING / FORCE * np.sin(FORCE * time / 2)
# -     return np.mean(np.cos((site - START) * angles - argument * np.sin(angles))) ** 2
# +     """From the eigenvectors of the Hamiltonian of one particle."""
# +     hops = np.eye(SITES, k=1) + np.eye(SITES, k=-1)
# +     levels, waves = np.linalg.eigh(np.diag(energies) - HOPPING * hops)
# +     return abs(waves[site] @ (np.exp(-1j * levels * time) * waves[START])) ** 2

# %% Change: Whole curve from one calculation
# `time_series` returns the value after every time step, together with its estimated error.
# - if __name__ == "__main__":
# + if __name__ == "__main__":
# +     evolution = pt.time_evolution(hopping + force, PERIOD, time_step=PERIOD / 200)
# +     series = pt.expectation(occupation[START], one_electron, evolution).time_series()
# +     for time, value, error in list(zip(series.times, series.values, series.estimated_errors))[::25]:
# +         print(f"{time / PERIOD:.3f} T   {value:.4f} ± {error:.4f}")
# +     print()

# %% Test
for distance in range(-6, 7):
    for time in (0.4, 2.0, PERIOD / 2, PERIOD):
        result = probability(START + distance, time)
        assert result.converged and abs(result.value - exact(START + distance, time)) <= result.estimated_error + 1e-9
