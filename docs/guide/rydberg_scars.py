# /// script
# dependencies = ["pathtube"]
# ///
"""A chain of atoms in optical tweezers, excited by a laser to Rydberg states, was expected to reach thermal equilibrium after a short time. In 2017 an
experiment with 51 atoms found lasting oscillations when every second atom was excited at the beginning, and none for most other states. The effect was named a quantum
many-body scar. This program follows the chain through two returns."""
import numpy as np
import pathtube as pt

ATOMS, REPULSION, REACH = 11, 12.0, 3                   # energies in units of the Rabi frequency
PERIOD = 2 * np.pi
TIMES = (0.375, 0.75, 1.125, 1.5, 2.25, 3.0)            # in Rabi periods

qubits = pt.Qubits(pt.Chain(ATOMS))
x, z = qubits.pauli_x, qubits.pauli_z
excited = [(1 - z[atom]) / 2 for atom in range(ATOMS)]
pairs = [(i, j) for i in range(ATOMS) for j in range(i + 1, min(i + REACH + 1, ATOMS))]
hamiltonian = sum(x) / 2 + sum(REPULSION / (j - i) ** 6 * excited[i] * excited[j] for i, j in pairs)

first_state = [(atom + 1) % 2 for atom in range(ATOMS)]                        # 1, 0, 1, 0, ...
same = sum((1 + z[atom] * z[atom + 1]) / 2 for atom in range(ATOMS - 1)) / (ATOMS - 1)


def share_of_equal_neighbours(time):
    evolution = pt.time_evolution(hamiltonian, time * PERIOD, time_step=0.01)
    problem = pt.expectation(same, qubits.computational_basis_state(first_state), evolution)
    return problem.compute(target_error=0.01)


def exact(times):
    """The same from a matrix for all 2048 states of the atoms."""
    states = np.arange(2 ** ATOMS)
    occupied = (states[:, None] >> np.arange(ATOMS)) & 1
    energies = sum(REPULSION / (j - i) ** 6 * occupied[:, i] * occupied[:, j] for i, j in pairs)
    matrix = np.diag(energies.astype(float))
    for atom in range(ATOMS):
        matrix[states, states ^ (1 << atom)] = 1 / 2
    levels, waves = np.linalg.eigh(matrix)
    start = waves[sum(state << atom for atom, state in enumerate(first_state))]
    equal = np.mean(occupied[:, 1:] == occupied[:, :-1], axis=1)
    return [np.abs(waves @ (np.exp(-1j * levels * time * PERIOD) * start)) ** 2 @ equal
            for time in times]


if __name__ == "__main__":
    print("Rabi periods   equal neighbours   estimated error   exact")
    for time, reference in zip(TIMES, exact(TIMES)):
        result = share_of_equal_neighbours(time)
        print(f"{time:.3f}          {result.value:.4f}"
              f"             {result.estimated_error:.4f}            {reference:.4f}")
