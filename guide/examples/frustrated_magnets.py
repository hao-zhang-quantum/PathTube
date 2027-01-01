# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Frustrated magnets"
# level = "advanced"
# summary = "Three neighbours cannot all point in opposite directions. Their best compromise lasts longer on the kagome lattice than on the triangular one."
# find = "the Heisenberg model in two dimensions, on triangles, or with spins that point in different directions"
# system = "interacting spins"
# lattice = "kagome and triangular"
# evolution = "constant Hamiltonian"
# observable = "single site"
# reference = "separate NumPy program"
# size = "108 spins"
# caption = '(a) Order of every spin of the kagome lattice, which is its component along the direction at the start. The ring marks the spin in the middle. (b) The order in the middle of both lattices. The line is the exact solution of a kagome cluster of 19 spins. The grey line marks the time of (a).'
# ///
"""Neighbouring spins of an antiferromagnet prefer opposite directions, which is possible for two spins but not for the three spins of a triangle. Classical
spins choose angles of 120 degrees. Quantum fluctuations weaken this order, and on the kagome lattice the spins may never order at all. This program starts with
the classical arrangement on a kagome and on a triangular lattice and computes how fast it is lost."""

# %% Model
# The spins interact with their nearest neighbours in the same way in all directions:
#
#     H = J \sum_{\langle ij \rangle} \mathbf{S}_i \cdot \mathbf{S}_j = \frac{J}{4} \sum_{\langle ij \rangle} \left( X_i X_j + Y_i Y_j + Z_i Z_j \right)
#
# At the start, spin $i$ points along the angle $\alpha_i$ in the xz plane, and the three angles in every triangle are 0, 120 and 240 degrees.
#
# Each spin has four neighbours on the kagome lattice and six on the triangular lattice.

# %% Observable
# The order that is left at the time $t$ is the component of a spin along its first direction. It is 1 at the start:
#
#     m_i(t) = \cos \alpha_i \, \langle Z_i \rangle + \sin \alpha_i \, \langle X_i \rangle

# %% Program
from math import cos, pi, sin

import pathtube as pt


def problem(lattice, third, time):
    """The order in the middle. `third` gives the place of a site in its triangle: 0, 1 or 2."""
    qubits, middle = pt.Qubits(lattice), lattice.center
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    angles = [2 * pi / 3 * third(*lattice.position(site)) for site in range(len(lattice))]

    hamiltonian = sum(x[i] * x[j] + y[i] * y[j] + z[i] * z[j] for i, j in lattice.bonds) / 4
    start = qubits.product_state([[cos(angle / 2), sin(angle / 2)] for angle in angles])
    order = cos(angles[middle]) * z[middle] + sin(angles[middle]) * x[middle]
    return pt.expectation(order, start, pt.time_evolution(hamiltonian, time))


def kagome(time):
    return problem(pt.KagomeLattice(6, 6), lambda row, column, corner: corner, time)


def triangular(time):
    return problem(pt.TriangularLattice(9, 9),
                   lambda row, column: (column + 2 * (row % 2)) % 3, time)


if __name__ == "__main__":
    print("time    kagome                triangular")
    for time in (0.25, 0.5, 0.75):
        first, second = (lattice(time).compute(target_error=0.01) for lattice in (kagome, triangular))
        print(f"{time:.2f}    {first.value:.4f} ± {first.estimated_error:.4f}       "
              f"{second.value:.4f} ± {second.estimated_error:.4f}")

# %% Check
# There is no formula for these magnets. The reference is a separate NumPy program that solves a part of the lattice exactly: the 19 spins closest to the
# middle. It uses that $\mathbf{S}_i \cdot \mathbf{S}_j$ exchanges two spins, up to a constant, and thus needs neither Pauli matrices nor gates.
# At short times a cluster of this size cannot be told from the infinite lattice. At $t = 0.5$ it differs from PathTube by 0.0003 on the kagome and by 0.006 on the
# triangular lattice, which is less than the estimated errors.
#
# The reference shares the Hamiltonian and the initial state with PathTube. It also is a finite cluster, like the windows that PathTube chooses for this
# problem, but it has another shape. The program is the last part of
# [the source of this page](https://github.com/hao-zhang-quantum/PathTube/blob/main/guide/examples/frustrated_magnets.py).

# %% Change: The Néel state on a square lattice
# Without triangles, all neighbours can be opposite. On a square lattice with four neighbours per spin, the Néel order is lost at a different speed than the order
# of the kagome lattice. The second column is the square lattice now.
# - def triangular(time):
# -     return problem(pt.TriangularLattice(9, 9),
# -                    lambda row, column: (column + 2 * (row % 2)) % 3, time)
# + def triangular(time):
# +     return problem(pt.SquareLattice(9, 9), lambda row, column: 1.5 * ((row + column) % 2), time)
# -     print("time    kagome                triangular")
# +     print("time    kagome                square")

# %% Change: Easy-plane magnets
# In many materials the coupling differs between the directions. Here the couplings within the plane of the spins remain, and the third one is switched off.
# -     hamiltonian = sum(x[i] * x[j] + y[i] * y[j] + z[i] * z[j] for i, j in lattice.bonds) / 4
# +     hamiltonian = sum(x[i] * x[j] + z[i] * z[j] for i, j in lattice.bonds) / 4

# %% Test
import numpy as np


def cluster(lattice, third, size, times):
    """The order in the middle of the `size` spins that are closest to it. Every bond is an exchange of two spins: S_i . S_j = (exchange - 1/2) / 2."""
    middle = lattice.center
    distances = [np.hypot(a - lattice.coordinates[middle][0], b - lattice.coordinates[middle][1]) for a, b in lattice.coordinates]
    chosen = sorted(range(len(lattice)), key=lambda site: (round(distances[site], 6), site))[:size]
    place = {site: number for number, site in enumerate(chosen)}
    angles = [2 * pi / 3 * third(*lattice.position(site)) for site in chosen]
    wave = np.ones(1)
    for angle in angles:                                                     # spin 0 is the first index
        wave = np.kron(wave, [cos(angle / 2), sin(angle / 2)])
    states, exchanges = np.arange(2 ** size), []
    for i, j in lattice.bonds:
        if i in place and j in place:
            a, b = size - 1 - place[i], size - 1 - place[j]
            different = (states >> a ^ states >> b) & 1
            exchanges.append(states ^ (different << a) ^ (different << b))
    found, now = [], 0.0
    for time in times:
        steps = max(1, round((time - now) / 0.05))
        for _ in range(steps):
            term = wave = wave.astype(complex)
            for order in range(1, 13):                                       # the exponential series
                term = -1j * (time - now) / steps / order * (sum(term[exchange] for exchange in exchanges) / 2 - len(exchanges) / 4 * term)
                wave = wave + term
        now, up, down = time, *wave.reshape(2, -1)
        found.append(cos(angles[0]) * (np.vdot(up, up) - np.vdot(down, down)).real + sin(angles[0]) * 2 * np.vdot(up, down).real)
    return found


for lattice, third, solve in ((pt.KagomeLattice(6, 6), lambda row, column, corner: corner, kagome),
                              (pt.TriangularLattice(9, 9), lambda row, column: (column + 2 * (row % 2)) % 3, triangular)):
    for time, reference in zip((0.25, 0.5), cluster(lattice, third, 19, (0.25, 0.5))):
        result = solve(time).compute(target_error=0.01)
        print(time, result.value, result.estimated_error, reference)
        assert abs(result.value - reference) < 0.01
