# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "One particle on a square lattice"
# level = "basics"
# summary = "A particle that starts on one site spreads as a wave, is reflected at the walls, and interferes with itself."
# find = "a single particle that hops on a two-dimensional lattice without any force"
# system = "one particle on a lattice"
# lattice = "square"
# evolution = "constant Hamiltonian"
# observable = "single site"
# reference = "exact formula"
# size = "49 sites"
# caption = '(a) Probability of finding the particle on each of the $7 \times 7$ sites at the time $t$. It starts in the middle. The colours follow the square root. (b) The probability along the row in the middle.'
# ///
"""A particle that is known to be on one site has no definite momentum, and therefore moves in all directions at once. Its probability does not spread like a
drop of ink. A wave runs outwards with a sharp front, and it interferes with itself as soon as it returns from the walls. This program follows one particle
on a square lattice of 7 by 7 sites."""

# %% Model
# The particle hops with amplitude $J$ between neighbouring sites:
#
#     H = -J \sum_{\langle ij \rangle} \left( |i\rangle\langle j| + |j\rangle\langle i| \right)
#
# Every site becomes one qubit, $|1\rangle$ with the particle and $|0\rangle$ without. Hopping between two sites is $(XX + YY)/2$. The lattice ends
# after seven sites in each direction, which makes it a box with walls.

# %% Observable
# The measured value is the probability of finding the particle on the site $s$ at the time $t$:
#
#     P_s(t) = \frac{1 - \langle Z_s \rangle}{2}

# %% Program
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

# %% Check
# The motions along the rows and along the columns are independent, so the probability is a product of two factors for a box in one dimension. Its waves are
# those of a string that is fixed at both ends:
#
#     P(r, c, t) = \left| A_r(t) \, A_c(t) \right|^2, \qquad A_r(t) = \frac{2}{L + 1} \sum_{k=1}^{L} \sin\frac{\pi k m}{L + 1} \, \sin\frac{\pi k (r + 1)}{L + 1} \; e^{2iJt \cos \frac{\pi k}{L + 1}}
#
# Here $L = 7$, and $m = 4$ is the middle. The formula shares the Hamiltonian with the program, and neither the qubits nor the time steps. All values agree with
# it to within the estimated error.

# %% Change: Start in a corner
# From a corner the wave can run in two directions only. The number $m$ in the formula changes with the start.
# - MIDDLE = SIDE // 2
# + MIDDLE = 0
# -         for site in ((3, 3), (3, 4), (4, 4)):
# +         for site in ((0, 0), (3, 3), (6, 6)):

# %% Change: A wall with a gap
# Sites with a high energy keep the particle out. Here they fill the fifth column except for one opening, and the particle reaches the last columns only through
# this gap. The exact column still shows the empty box.
# - hamiltonian = -HOPPING / 2 * sum(x[i] * x[j] + y[i] * y[j] for i, j in lattice.bonds)
# + hamiltonian = -HOPPING / 2 * sum(x[i] * x[j] + y[i] * y[j] for i, j in lattice.bonds)
# + hamiltonian += 20 * HOPPING * sum((1 - z[row, 4]) / 2 for row in range(SIDE) if row != 3)
# -         for site in ((3, 3), (3, 4), (4, 4)):
# +         for site in ((3, 3), (3, 6), (0, 6)):

# %% Change: A triangular lattice
# On another lattice only the neighbours change. The formula holds on a square lattice only, so the exact column shows nan.
# - lattice = pt.SquareLattice(SIDE, SIDE)
# + lattice = pt.TriangularLattice(SIDE, SIDE)
# -     return abs(amplitude(row) * amplitude(column)) ** 2
# +     return float("nan")

# %% Test
total = 0.0
for row in range(SIDE):
    for column in range(SIDE):
        result = probability(row, column, 1.5)
        assert abs(result.value - exact(row, column, 1.5)) <= result.estimated_error
        total += result.value
assert abs(total - 1) < 1e-4
