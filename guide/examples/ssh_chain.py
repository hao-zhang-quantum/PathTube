# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Edge states of the SSH chain"
# level = "advanced"
# summary = "On a chain with alternating bonds, a particle stays at the end or leaves it, depending on which bond comes first."
# find = "a topological insulator, or hopping that differs from bond to bond"
# system = "one particle on a lattice"
# lattice = "chain"
# evolution = "constant Hamiltonian"
# observable = "single site"
# reference = "matrix diagonalization"
# size = "40 sites"
# caption = '(a) Probability of finding the particle on each site. It starts at site 0, the end of the chain, and the first bond has the strength $v$. The colours follow the square root. (b) The probability at the end.'
# ///
"""The simplest topological insulator is a chain whose bonds are alternately weak and strong. If it ends with a weak bond, there is a state at the end whose
energy lies in the middle of the gap, and a particle that is placed there remains. If it ends with a strong bond, the state is missing and the particle
leaves. This program computes the probability that the particle is still at the end."""

# %% Model
# In the model of Su, Schrieffer and Heeger, a particle hops with amplitude $v$ inside a cell of two sites and with amplitude $w$ from one cell to the next:
#
#     H = -v \sum_{c} \left( |c, A\rangle\langle c, B| + \mathrm{h.c.} \right) - w \sum_{c} \left( |c, B\rangle\langle c + 1, A| + \mathrm{h.c.} \right)
#
# The chain begins with the bond $v$. For $v < w$ there is an edge state. It lives on the sites $A$ only, and its amplitude changes by the factor $-v/w$ from
# cell to cell. Every site is one qubit, $|1\rangle$ with the particle and $|0\rangle$ without.

# %% Observable
# The particle starts on the first site of the chain. The measured value is the probability that it is still there at the time $t$:
#
#     P(t) = \frac{1 - \langle Z_{\mathrm{first}} \rangle}{2}

# %% Program
import numpy as np
import pathtube as pt

SITES, END = 40, 0

qubits = pt.Qubits(pt.Chain(SITES))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
at_the_end = qubits.computational_basis_state([int(site == END) for site in range(SITES)])


def bonds(v, w):
    """The strength of every bond, from the end on."""
    return [v if site % 2 == 0 else w for site in range(SITES - 1)]


def remains(v, w, time):
    """The probability that the particle is still at the end."""
    hamiltonian = -sum(strength / 2 * (x[i] * x[i + 1] + y[i] * y[i + 1])
                       for i, strength in enumerate(bonds(v, w)))
    evolution = pt.time_evolution(hamiltonian, time)
    return pt.expectation((1 - z[END]) / 2, at_the_end, evolution).compute(target_error=1e-3)


def exact(v, w, time):
    """The same from a matrix with one row for every site."""
    matrix = -np.diag(bonds(v, w), 1) - np.diag(bonds(v, w), -1)
    energies, states = np.linalg.eigh(matrix)
    return abs(np.sum(states[END] ** 2 * np.exp(-1j * energies * time))) ** 2


if __name__ == "__main__":
    print("v     w     time   remains   estimated error   exact")
    for v, w in ((0.5, 1.0), (1.0, 1.0), (1.0, 0.5)):
        for time in (2.0, 10.0, 20.0):
            result = remains(v, w, time)
            print(f"{v:.1f}   {w:.1f}   {time:4.0f}   {result.value:.5f}   "
                  f"{result.estimated_error:.0e}             {exact(v, w, time):.5f}")

# %% Check
# One particle on 40 sites is a matrix with 40 rows. NumPy diagonalizes it, and all values agree to within the estimated error. The two calculations share
# the list of bonds and nothing else.
#
# The late values also follow from the edge state alone. Its weight on the site at the end is $1 - (v/w)^2$, the rest of the wave leaves, and the probability
# approaches the square of this weight. For $v = w/2$ that is $0.5625$. The values at $t = 10$ and 20 still oscillate about it, because the rest leaves slowly.

# %% Change: Random bonds
# Disorder in the bonds does not remove the edge state, as long as the bonds between the cells remain the stronger ones. Its energy stays at zero, since the
# bonds connect only sites $A$ with sites $B$. In the other two cases the random bonds reflect the particle, so that it can come back:
# for $v = 1$ and $w = 0.5$ the probability is 0.003 at $t = 10$ and 0.37 at $t = 20$.
# -     return [v if site % 2 == 0 else w for site in range(SITES - 1)]
# +     noise = np.random.default_rng(1).uniform(-0.2, 0.2, SITES - 1)
# +     return [(v if site % 2 == 0 else w) + noise[site] for site in range(SITES - 1)]

# %% Change: Start next to the end
# The edge state has no weight on the second site. A particle that starts there leaves in all three cases.
# - SITES, END = 40, 0
# + SITES, END = 40, 1

# %% Test
for v, w, time in ((0.3, 1.0, 7.0), (0.8, 0.6, 5.0)):
    result = remains(v, w, time)
    assert abs(result.value - exact(v, w, time)) <= result.estimated_error
assert abs(np.mean([exact(0.5, 1.0, time) for time in np.arange(15, 35, 0.1)]) - 0.5625) < 0.01
