# /// script
# dependencies = ["pathtube"]
# ///
"""In 2006 Kitaev found a magnet in two dimensions that can be solved exactly and is a spin liquid: its spins never order, and its excitations are
anyons. The model started the search for materials with such a state and is a basis for topological quantum computing. This program puts all spins up,
switches the model on, and follows the correlations on the three kinds of bonds."""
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
