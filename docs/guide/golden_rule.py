# /// script
# dependencies = ["pathtube"]
# ///
"""An excited atom is coupled to many modes of the electromagnetic field, and each coupling is weak. Together they make the atom decay, and the
probability of finding it excited falls exponentially. Fermi's golden rule gives the rate. This program follows one atom and 61 modes."""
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
