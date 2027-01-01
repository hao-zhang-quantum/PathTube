# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Light cone of interacting fermions"
# level = "advanced"
# summary = "After a quench, density correlations on a half-filled chain spread no faster than a light cone allows."
# find = "many interacting fermions on a chain (t-V or XXZ model), and how fast correlations between them spread"
# system = "fermions in one dimension"
# lattice = "chain"
# evolution = "constant Hamiltonian"
# observable = "correlation"
# reference = "exact formula"
# size = "40 sites"
# caption = '(a) Correlation of two densities for a repulsion $V$. The colours follow its square root, and cells with an estimated error above 0.005 are grey. The dashed line is $d = 4Jt$, the light cone without repulsion. (b) The same at $Jt = 1$. The line is the exact solution of a chain of 22 sites with the same $V$, and the grey circles show the free case for comparison. Points with an estimated error above 0.005 are left out.'
# ///
"""Fermions fill every second site of a chain and are then allowed to hop. Their densities become correlated, and the correlations spread at a finite
speed, even though quantum mechanics has no speed of light built in. This program computes the correlation of two sites at any distance, with or
without a repulsion between neighbours."""

# %% Model
# Spinless fermions hop with amplitude $J$ and repel each other on neighbouring sites:
#
#     H = -J \sum_i \left( c^\dagger_i c_{i+1} + \mathrm{h.c.} \right) + V \sum_i \left( n_i - \frac{1}{2} \right) \left( n_{i+1} - \frac{1}{2} \right)
#
# The Jordan-Wigner transformation turns them into qubits. On an open chain with nearest-neighbour hopping its signs cancel, so that a filled site is
# $|1\rangle$, the density is $n = (1 - Z)/2$, hopping is $(XX + YY)/2$, and the repulsion is $V ZZ/4$. The state with every second site filled is the
# Néel state.

# %% Observable
# The measured value is the connected correlation of the densities on two sites at the distance $d$:
#
#     C(d, t) = \langle n_i n_{i+d} \rangle - \langle n_i \rangle \langle n_{i+d} \rangle = \frac{\langle Z_i Z_{i+d} \rangle - \langle Z_i \rangle \langle Z_{i+d} \rangle}{4}
#
# Without repulsion, the fastest fermions move with velocity $2J$, and two of them that start at the same place in opposite directions correlate sites
# up to $d = 4Jt$. With repulsion the velocity is a different one.

# %% Program
import numpy as np
import pathtube as pt

SITES, HOPPING, REPULSION, TIME, FARTHEST = 40, 1.0, 2.0, 1.0, 7
MIDDLE = SITES // 2

qubits = pt.Qubits(pt.Chain(SITES))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z


def hamiltonian(repulsion):
    return sum(-HOPPING / 2 * (x[i] * x[j] + y[i] * y[j]) + repulsion / 4 * z[i] * z[j]
               for i, j in qubits.lattice.bonds)


def correlation(distance, time, repulsion):
    """C(d, t) and its estimated error."""
    evolution = pt.time_evolution(hamiltonian(repulsion), time)
    first, second = z[MIDDLE], z[MIDDLE + distance]
    pair, one, two = (
        pt.expectation(observable, qubits.neel_state(), evolution).compute(target_error=0.002)
        for observable in (first * second, first, second))
    value = pair.value - one.value * two.value
    error = (pair.estimated_error + abs(two.value) * one.estimated_error
             + abs(one.value) * two.estimated_error)
    return value / 4, error / 4


def exact(distance, time):
    """Without repulsion, -J_d(4 J t)^2 / 4 with the Bessel function J_d, on an infinite chain."""
    angles = 2 * np.pi * np.arange(200) / 200
    bessel = np.mean(np.cos(distance * angles - 4 * HOPPING * time * np.sin(angles)))
    return -bessel ** 2 / 4


if __name__ == "__main__":
    print(f"J t = {HOPPING * TIME:g}")
    print(f"distance   V = 0                exact       V = {REPULSION / HOPPING:g} J")
    for distance in range(1, FARTHEST + 1):
        free, free_error = correlation(distance, TIME, repulsion=0.0)
        value, error = correlation(distance, TIME, REPULSION)
        print(f"{distance}         {free:+.4f} ± {free_error:.4f}   {exact(distance, TIME):+.4f}   "
              f"{value:+.4f} ± {error:.4f}")

# %% Check
# Without repulsion the fermions are free, and the exact column follows from Wick's theorem:
#
#     C(d, t) = -\frac{1}{4} J_d(4Jt)^2
#
# Here $J_d$ is a Bessel function. The formula shares the Hamiltonian with the program, but not the qubits, and not the windows, which are the short pieces of
# the chain that PathTube solves exactly. All values agree to within the estimated error.
#
# With repulsion no closed formula is known for this correlation. The reference is then a shorter chain that is solved exactly: a separate NumPy program follows
# all 705,432 ways to place 11 fermions on 22 sites. At $V = 2J$ and $Jt = 1$ it gives the same correlations at all distances up to 8, to within the
# estimated error. It is the last part of [the source of this page](https://github.com/hao-zhang-quantum/PathTube/blob/main/guide/examples/fermion_light_cone.py).

# %% Change: Attraction
# The correlations do not change when $V$ changes its sign. The state, the Hamiltonian and the densities are real, so an evolution backwards in time gives
# the same densities, and a change of sign on every second site turns $-H(V)$ into $H(-V)$. The output shows it to all four digits.
# - SITES, HOPPING, REPULSION, TIME, FARTHEST = 40, 1.0, 2.0, 1.0, 7
# + SITES, HOPPING, REPULSION, TIME, FARTHEST = 40, 1.0, -2.0, 1.0, 7

# %% Change: Second-neighbour repulsion
# A Hamiltonian may have terms between any two qubits. Here second neighbours repel each other as well, with half the strength, $V/2$. This competes with
# the order that the first neighbours prefer.
# -     return sum(-HOPPING / 2 * (x[i] * x[j] + y[i] * y[j]) + repulsion / 4 * z[i] * z[j]
# +     further = sum(repulsion / 8 * z[i] * z[i + 2] for i in range(SITES - 2))
# +     return further + sum(-HOPPING / 2 * (x[i] * x[j] + y[i] * y[j]) + repulsion / 4 * z[i] * z[j]

# %% Change: Two dimensions
# On a square lattice the same Hamiltonian describes bosons that cannot share a site. Fermions would need the Jordan-Wigner signs there, which this
# version of PathTube does not provide. The exact column shows nan, because the formula holds on a
# chain only.
# - SITES, HOPPING, REPULSION, TIME, FARTHEST = 40, 1.0, 2.0, 1.0, 7
# - MIDDLE = SITES // 2
# + ROWS, COLUMNS, HOPPING, REPULSION, TIME, FARTHEST = 6, 8, 1.0, 2.0, 0.2, 2
# + MIDDLE = 2 * COLUMNS + 3
# - qubits = pt.Qubits(pt.Chain(SITES))
# + qubits = pt.Qubits(pt.SquareLattice(ROWS, COLUMNS))
# -     return -bessel ** 2 / 4
# +     return float("nan")

# %% Test
for distance in range(1, 8):
    for time in (0.5, 1.0):
        value, error = correlation(distance, time, 0.0)
        assert abs(value - exact(distance, time)) <= error


def short_chain(sites, time, repulsion, steps=20):
    """C(d, t) for d = 1, 2, ... from the wave function of a chain that is half filled, with the pair of sites in the middle. The hopping carries no
    sign between neighbours."""
    states = np.arange(2 ** sites)
    filled = np.array([states >> site & 1 for site in range(sites)])
    half = filled.sum(axis=0) == sites // 2
    states, filled = states[half], filled[:, half]
    energy = repulsion * np.sum((filled[:-1] - 0.5) * (filled[1:] - 0.5), axis=0)
    hops = [(moved, np.searchsorted(states, states[moved] ^ (3 << site)))
            for site in range(sites - 1) for moved in [np.flatnonzero(filled[site] != filled[site + 1])]]
    wave = (states == sum(1 << site for site in range(0, sites, 2))).astype(complex)
    for _ in range(steps):
        term = wave
        for order in range(1, 25):                                        # the exponential series
            product = energy * term
            for moved, target in hops:
                product[target] -= HOPPING * term[moved]
            term = -1j * time / steps / order * product
            wave = wave + term
    weight, found = abs(wave) ** 2, []
    for distance in range(1, 9):
        first, second = filled[(sites - distance) // 2], filled[(sites + distance) // 2]
        found.append(weight @ (first * second) - weight @ first * (weight @ second))
    return found


for distance, reference in enumerate(short_chain(16, 1.0, 2.0)[:5], 1):
    assert abs(correlation(distance, 1.0, 2.0)[0] - reference) < 0.001
