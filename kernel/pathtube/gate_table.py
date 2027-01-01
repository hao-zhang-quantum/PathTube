"""The gates of an evolution as arrays, as the kernel for state vectors reads them. The windows of an evolution share the matrices."""
import numpy as np

ONES = np.array([0, 1, 1, 2])


class GateTable:
    """`qubits` has a row (first, second) for every gate, twice the same qubit for a gate on one qubit; `matrix_of` says which of the `matrices`
    it has. A matrix on one qubit is in the upper left corner."""

    def __init__(self, evolution):
        gates, numbers = evolution.gates, {}
        self.matrix_of = np.array([numbers.setdefault(id(gate.matrix), len(numbers)) for gate in gates], dtype=np.int64)
        self.qubits = np.array([(gate.qubits[0], gate.qubits[-1]) for gate in gates], dtype=np.int64).reshape(-1, 2)
        self.times = np.array([gate.time for gate in gates], dtype=float)
        self.time_tolerance = evolution.time_tolerance
        self.matrices = np.zeros((len(numbers), 4, 4), dtype=complex)
        for number, first in zip(*np.unique(self.matrix_of, return_index=True)):
            matrix = gates[first].matrix
            self.matrices[number, :len(matrix), :len(matrix)] = matrix
        self.conserving = conserve_ones(self.matrices)

    def window(self, indices, number):
        """The gates with these indices, with number[qubit] as the qubits."""
        window, places = object.__new__(GateTable), np.zeros(max(number) + 1, dtype=np.int64)
        places[list(number)] = list(number.values())
        window.matrix_of, window.qubits, window.times = self.matrix_of[indices], places[self.qubits[indices]], self.times[indices]
        window.time_tolerance, window.matrices, window.conserving = self.time_tolerance, self.matrices, self.conserving
        return window

    def ends(self, times):
        """How many gates have been applied at every time."""
        return np.searchsorted(self.times, np.asarray(times, dtype=float) + self.time_tolerance, side="right")

    def conserves_ones(self):
        return bool(self.conserving[self.matrix_of].all())


def conserve_ones(matrices):
    """Which of the matrices conserve the number of ones. They act on two qubits, or on one, also if they are in the upper left corner."""
    sizes, ones = np.abs(matrices), ONES[:matrices.shape[-1]]
    return ~(sizes[:, ones[:, None] != ones[None, :]].max(axis=1, initial=0) > 1e-14 * sizes.max(axis=(1, 2), initial=0))


def matrix_conserves_ones(matrix):
    return bool(conserve_ones(matrix[None])[0])


def matrix_numbers(gates):
    """The same number for gates with the same matrix and time. Two Hamiltonians can give the same matrix, but not the same derivative."""
    numbers, contents, found = {}, {}, []
    for gate in gates:
        if id(gate.matrix) not in contents:
            generator = gate.generator
            contents[id(gate.matrix)] = gate.matrix.tobytes(), generator and (generator.hamiltonian.tobytes(), generator.duration)
        found.append(numbers.setdefault((contents[id(gate.matrix)], gate.time), len(numbers)))
    return found


def layer_numbers(gates):
    """The gates of a layer follow each other and commute, because they act on different qubits or are diagonal. In a uniform system the layers
    look the same everywhere, although the gates in them are applied one by one."""
    diagonal, layer, found = {}, 0, []
    changed, touched = set(), set()              # by a gate of the layer that is not diagonal, and by any
    for gate in gates:
        if id(gate.matrix) not in diagonal:
            diagonal[id(gate.matrix)] = np.count_nonzero(gate.matrix - np.diag(np.diag(gate.matrix))) == 0
        if not (changed if diagonal[id(gate.matrix)] else touched).isdisjoint(gate.qubits):
            layer, changed, touched = layer + 1, set(), set()
        touched.update(gate.qubits)
        if not diagonal[id(gate.matrix)]:
            changed.update(gate.qubits)
        found.append(layer)
    return found


def is_symmetric(gate):
    """Whether the two qubits of a gate can be exchanged."""
    if len(gate.qubits) != 2:
        return False
    matrices = [gate.matrix] + ([gate.generator.hamiltonian] if gate.generator else [])
    return all(np.array_equal(matrix, matrix[np.ix_([0, 2, 1, 3], [0, 2, 1, 3])]) for matrix in matrices)
