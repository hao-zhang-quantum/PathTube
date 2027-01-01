# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Kitaev honeycomb model"
# level = "landmark"
# summary = "A magnet that turns into free Majorana fermions in a random field of fluxes, compared with this exact solution."
# find = "a spin liquid, or a spin model in which every bond couples another component"
# system = "interacting spins"
# lattice = "honeycomb"
# evolution = "constant Hamiltonian"
# observable = "correlation"
# reference = "free fermions"
# size = "48 spins"
# caption = '(a) Correlation of the two spins on a bond in the middle, for all times and couplings $K_z$. The other two couplings are $K$. (b) The correlation at $K_z = K$. The error of the exact curve from the choice of the fluxes is below 0.01.'
# paper = "A. Kitaev, Anyons in an exactly solved model and beyond, Annals of Physics 321, 2 (2006)"
# paper_url = "https://doi.org/10.1016/j.aop.2005.10.005"
# ///
"""In 2006 Kitaev found a magnet in two dimensions that can be solved exactly and is a spin liquid: its spins never order, and its excitations are
anyons. The model started the search for materials with such a state and is a basis for topological quantum computing. This program puts all spins up,
switches the model on, and follows the correlations on the three kinds of bonds."""

# %% Model
# Every site of a honeycomb lattice has three bonds, and each of them couples another component of the spins:
#
#     H = -K_x \sum_{x \text{ bonds}} X_i X_j - K_y \sum_{y \text{ bonds}} Y_i Y_j - K_z \sum_{z \text{ bonds}} Z_i Z_j
#
# Kitaev writes every spin with Majorana operators. On every bond a sign $u_{ij} = \pm 1$ remains constant in time, and the rest is a single free Majorana
# fermion $c_i$ per site that hops in the background of these signs:
#
#     H = \frac{i}{4} \sum_{ij} A_{ij} c_i c_j, \qquad A_{ij} = 2 K_{ij} u_{ij}, \qquad X_i X_j = -i u_{ij} c_i c_j \text{ on an } x \text{ bond}
#
# The product of the signs around a hexagon is its flux, and it is conserved.

# %% Observable
# The measured value is the correlation of two neighbours in the component that their bond couples:
#
#     C_x = \langle X_i X_j \rangle, \qquad C_y = \langle Y_i Y_j \rangle, \qquad C_z = \langle Z_i Z_j \rangle

# %% Program
import numpy as np
import pathtube as pt

lattice = pt.HoneycombLattice(4, 4)
qubits = pt.Qubits(lattice)
bonds = dict(zip("xyz", lattice.bonds_by_direction))
paulis = {"x": qubits.pauli_x, "y": qubits.pauli_y, "z": qubits.pauli_z}
in_the_middle = {name: next(bond for bond in bonds[name] if lattice.center in bond)
                 for name in "xyz"}


def hamiltonian(couplings):
    return -sum(couplings[name] * paulis[name][i] * paulis[name][j]
                for name in "xyz" for i, j in bonds[name])


def correlation(name, couplings, time):
    """Of the two spins on a bond in the middle, starting with all spins up."""
    i, j = in_the_middle[name]
    evolution = pt.time_evolution(hamiltonian(couplings), time)
    observable = paulis[name][i] * paulis[name][j]
    return pt.expectation(observable, qubits.all_zeros(), evolution).compute(target_error=0.02)


def exact(name, couplings, time, samples=1000):
    """The average of free Majorana fermions over random signs on the bonds."""
    signs = np.zeros((samples, len(lattice), len(lattice)))
    strength = np.zeros((len(lattice), len(lattice)))
    generator = np.random.default_rng(1)
    for kind in "xyz":
        for i, j in bonds[kind]:
            signs[:, i, j] = generator.choice([-1, 1], samples)
            signs[:, j, i] = -signs[:, i, j]
            strength[i, j] = strength[j, i] = couplings[kind]
    energies, modes = np.linalg.eigh(2j * strength * signs)
    hopped = (modes * np.exp(-1j * energies * time)[:, None]) @ modes.conj().swapaxes(1, 2)
    i, j = in_the_middle[name]
    first, second = np.array(bonds["z"]).T              # only these bonds are correlated at t = 0
    pairs = hopped[:, i, first] * hopped[:, j, second] - hopped[:, i, second] * hopped[:, j, first]
    return np.mean(signs[:, i, j] * np.sum(signs[:, first, second] * pairs, axis=1)).real


if __name__ == "__main__":
    couplings = {"x": 1.0, "y": 1.0, "z": 1.0}
    print("time   bond   correlation   estimated error   exact")
    for time in (0.2, 0.4, 0.6):
        for name in "xyz":
            result = correlation(name, couplings, time)
            print(f"{time}    {name}      {result.value:+.4f}       {result.estimated_error:.4f}"
                  f"            {exact(name, couplings, time):+.4f}")

# %% Check
# The exact column is Kitaev's solution, Eq. (13) of the paper. If all spins point up, every arrangement of signs has the same probability, so the result is an average
# over random signs. Each of them is a matrix with one row per site. The calculation shares the Hamiltonian and the lattice with the program, but describes fermions
# and not spins. Its statistical error with 1000 arrangements is about 0.005.
#
# For equal couplings, the three correlations add up to the energy of a site pair, apart from the factor $-K$. The energy is conserved and all of it is on the $z$ bonds at the beginning, so
# their sum has to stay at 1.

# %% Change: The conserved flux
# The flux through a hexagon is a product of six Pauli matrices, one for each corner and along the bond that points outwards. Equation (6) of the paper defines it, and it
# commutes with every term of the Hamiltonian. In this change the six spins around a hexagon start along these directions, so that the flux is 1. It stays exactly 1, while
# each of the six spins loses its direction.
# - if __name__ == "__main__":
# + hexagon = [lattice.site(line, place) for line in (1, 2) for place in (3, 4, 5)]
# + outwards = {site: name for site in hexagon for name in "xyz" for bond in bonds[name]
# +             if site in bond and not set(bond) <= set(hexagon)}
# + along = {"x": [1, 1], "y": [1, 1j], "z": [1, 0]}
# + start = qubits.product_state([along[outwards.get(site, "z")] for site in range(len(lattice))])
# +
# +
# + def measure(observable, couplings, time):
# +     evolution = pt.time_evolution(hamiltonian(couplings), time)
# +     return pt.expectation(observable, start, evolution).compute(target_error=0.01).value
# +
# +
# + if __name__ == "__main__":
# -     print("time   bond   correlation   estimated error   exact")
# +     print("time   flux       one spin")
# +     flux = 1
# +     for site, name in outwards.items():
# +         flux = flux * paulis[name][site]
# +     one_spin = paulis[outwards[hexagon[0]]][hexagon[0]]
# -         for name in "xyz":
# -             result = correlation(name, couplings, time)
# -             print(f"{time}    {name}      {result.value:+.4f}       {result.estimated_error:.4f}"
# -                   f"            {exact(name, couplings, time):+.4f}")
# +         print(f"{time}    {measure(flux, couplings, time):+.6f}"
# +               f"  {measure(one_spin, couplings, time):+.4f}")

# %% Change: One strong bond
# If $K_z$ is much larger than the other two, the spins on every $z$ bond stay together, and the model becomes the toric code of these pairs. The correlation on the
# $z$ bonds then stays above 0.8.
# -     couplings = {"x": 1.0, "y": 1.0, "z": 1.0}
# +     couplings = {"x": 0.3, "y": 0.3, "z": 1.0}

# %% Test
couplings = {"x": 0.7, "y": 1.0, "z": 1.3}
for name in "xyz":
    result = correlation(name, couplings, 0.5)
    assert abs(result.value - exact(name, couplings, 0.5, samples=4000)) <= result.estimated_error + 0.01
