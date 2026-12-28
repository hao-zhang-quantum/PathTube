"""Common gates. Every function returns a Gate; `unitary` takes any 2 x 2 or 4 x 4 unitary matrix."""
import numpy as np

from .evolution import Gate
from .operators import PAULI_MATRICES


def unitary(matrix, *qubits):
    return Gate(matrix, qubits)


def pauli_x(qubit):
    return Gate(PAULI_MATRICES["X"], (qubit,))


def pauli_y(qubit):
    return Gate(PAULI_MATRICES["Y"], (qubit,))


def pauli_z(qubit):
    return Gate(PAULI_MATRICES["Z"], (qubit,))


def hadamard(qubit):
    return Gate(np.array([[1, 1], [1, -1]]) / np.sqrt(2), (qubit,))


def rotation(letter, qubit, angle):
    return Gate(np.cos(angle / 2) * np.eye(2) - 1j * np.sin(angle / 2) * PAULI_MATRICES[letter], (qubit,))


def rotation_x(qubit, angle):
    return rotation("X", qubit, angle)


def rotation_y(qubit, angle):
    return rotation("Y", qubit, angle)


def rotation_z(qubit, angle):
    return rotation("Z", qubit, angle)


def rotation_of_two(letters, first, second, angle):
    paulis = np.kron(PAULI_MATRICES[letters[0]], PAULI_MATRICES[letters[1]])
    return Gate(np.cos(angle / 2) * np.eye(4) - 1j * np.sin(angle / 2) * paulis, (first, second))


def rotation_xx(first, second, angle):
    return rotation_of_two("XX", first, second, angle)


def rotation_yy(first, second, angle):
    return rotation_of_two("YY", first, second, angle)


def rotation_zz(first, second, angle):
    return rotation_of_two("ZZ", first, second, angle)


def controlled_not(control, target):
    return Gate(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]), (control, target))


def controlled_z(first, second):
    return Gate(np.diag([1, 1, 1, -1]), (first, second))


def iswap(first, second):
    return Gate(np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]]), (first, second))


def fermionic_simulation(first, second, swap_angle, phase_angle):
    """The fSim gate: a partial swap of |01> and |10> by swap_angle, and a phase exp(-i phase_angle) on |11>."""
    cosine, sine = np.cos(swap_angle), -1j * np.sin(swap_angle)
    return Gate(np.array([[1, 0, 0, 0], [0, cosine, sine, 0], [0, sine, cosine, 0], [0, 0, 0, np.exp(-1j * phase_angle)]]), (first, second))
