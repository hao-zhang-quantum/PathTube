"""Exact reference values from the full state vector, written without the kernel of the package."""
import numpy as np

PAULI = {"X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}


def apply(vector, matrix, qubits):
    number_of_qubits, count = int(np.log2(vector.size)), len(qubits)
    tensor = np.moveaxis(vector.reshape([2] * number_of_qubits), qubits, range(count))
    shape = tensor.shape
    tensor = (matrix @ tensor.reshape(2 ** count, -1)).reshape(shape)
    return np.moveaxis(tensor, range(count), qubits).reshape(-1)


def product_vector(initial_state):
    vector = np.ones(1, dtype=complex)
    for state in initial_state.single_qubit_states:
        vector = np.kron(vector, state)
    return vector


def apply_operator(vector, operator):
    total = np.zeros_like(vector)
    for string, coefficient in operator.terms.items():
        part = vector
        for qubit, letter in string:
            part = apply(part, PAULI[letter], (qubit,))
        total = total + coefficient * part
    return total


def exact_expectation(observable, initial_state, evolution):
    vector = product_vector(initial_state)
    for gate in evolution.gates:
        vector = apply(vector, gate.matrix, gate.qubits)
    return np.vdot(vector, apply_operator(vector, observable)).real
