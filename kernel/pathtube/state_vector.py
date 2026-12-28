"""Exact solution of small problems with the complete state vector.

Every configuration of the qubits is kept, or every configuration with the right number of ones if the evolution conserves it. One evolution
gives the expectation values of any number of Pauli strings at any number of times.
"""
from math import comb

import numpy as np

from ._state_vector import Basis
from .compiler import collect_steps, product_of_gates
from .derivatives import derivative_of_product
from .sparse_state import number_of_threads

BYTES_PER_AMPLITUDE = 16
BITS_OF_A_BLOCK = 13                 # see LOW_BITS in state_vector.cpp
BYTES_PER_BLOCK = 24
MAX_QUBITS = 64
ONES = np.array([0, 1, 1, 2])


class NumpyBasis:
    """The configurations of the qubits, qubit q being bit q, or only those with `ones` ones (-1: all). See state_vector.cpp."""

    def __init__(self, qubits, ones):
        self.conserving = ones >= 0
        self.configurations = configurations_with(qubits, ones) if self.conserving else np.arange(2 ** qubits, dtype=np.int64)
        self.size = self.configurations.size

    def index(self, configuration):
        position = int(np.searchsorted(self.configurations, configuration))
        return position if position < self.size and self.configurations[position] == configuration else -1

    def positions(self, configurations):
        """Positions in the basis, and which of the configurations are in it."""
        position = np.minimum(np.searchsorted(self.configurations, configurations), self.size - 1)
        return position, self.configurations[position] == configurations

    def apply(self, amplitudes, pairs, matrices, threads=1):
        for (first, second), matrix in zip(pairs, matrices):
            label = 2 * (self.configurations >> first & 1) + (self.configurations >> second & 1)
            environment = self.configurations & ~((1 << first) | (1 << second))
            total = np.zeros_like(amplitudes)
            for source in range(4):
                position, present = self.positions(environment | (source >> 1) << first | (source & 1) << second)
                total += np.where(present, matrix[label, source] * amplitudes[position], 0)
            amplitudes[:] = total if not self.conserving else total * np.conj(matrix[0, 0])

    def _partners(self, amplitudes, flip, sign):
        """string |amplitudes>"""
        partner = self.configurations ^ np.int64(flip)
        position, present = self.positions(partner)
        phase = 1j ** (bin(flip & sign).count("1") % 4)
        return np.where(present, phase * (1 - 2 * parity_and_count(partner & np.int64(sign), 62)[0]) * amplitudes[position], 0)

    def expectation_values(self, amplitudes, flips, signs, threads=1):
        return [float(np.vdot(amplitudes, self._partners(amplitudes, flip, sign)).real) for flip, sign in zip(flips, signs)]

    def apply_strings(self, amplitudes, flips, signs, coefficients, threads=1):
        total = np.zeros_like(amplitudes)
        for flip, sign, coefficient in zip(flips, signs, coefficients):
            total += coefficient * self._partners(amplitudes, flip, sign)
        return total

    def transition_matrix(self, bra, ket, first, second, threads=1):
        label = 2 * (self.configurations >> first & 1) + (self.configurations >> second & 1)
        environment, result = self.configurations & ~((1 << first) | (1 << second)), np.zeros((4, 4), dtype=complex)
        for row in range(4):
            position, present = self.positions(environment | (row >> 1) << first | (row & 1) << second)
            products = np.where(present, bra[position].conj() * ket, 0)
            for column in range(4):
                result[row, column] = products[label == column].sum()
        return result


def configurations_with(qubits, ones):
    """All configurations with the given number of ones, in increasing order."""
    by_count = {0: np.zeros(1, dtype=np.int64)}
    for qubit in range(qubits):
        needed, bit, none = range(max(0, ones - (qubits - qubit - 1)), min(ones, qubit + 1) + 1), np.int64(1 << qubit), np.zeros(0, dtype=np.int64)
        by_count = {count: np.concatenate([by_count.get(count, none), by_count.get(count - 1, none) | bit]) for count in needed}
    return by_count[ones]


def parity_and_count(configurations, qubits):
    count = np.zeros(configurations.shape, dtype=np.int64)
    for qubit in range(qubits):
        count += configurations >> qubit & 1
    return count % 2, count


class TooLarge(ValueError):
    """The state vector would not fit into the memory limit."""


class StateVector:
    """The state of an ExpectationValue, all of whose qubits are simulated. `keep_all` keeps configurations with every number of ones."""

    def __init__(self, expectation, keep_all=False, compiled=True, memory_limit=np.inf):
        self.expectation = expectation
        self.number_of_qubits = max(2, expectation.initial_state.number_of_qubits)          # a single qubit gets an idle partner
        self.ones = -1 if keep_all else conserved_ones(expectation.initial_state, expectation.evolution.gates)
        needed = bytes_needed(self.number_of_qubits, self.ones, states=2)
        if needed > memory_limit:
            raise TooLarge(f"this needs state vectors of {needed / 1e9:.3g} GB, more than memory_limit")
        self.basis = (Basis if compiled else NumpyBasis)(self.number_of_qubits, self.ones)
        self.known_matrices = {}

    def initial_amplitudes(self):
        states = list(self.expectation.initial_state.single_qubit_states)
        states += [np.array([1, 0], dtype=complex)] * (self.number_of_qubits - len(states))
        if self.ones < 0:
            amplitudes = np.ones(1, dtype=complex)
            for state in states:
                amplitudes = np.kron(state, amplitudes)
            return amplitudes
        amplitudes = np.zeros(self.basis.size, dtype=complex)
        amplitudes[self.basis.index(sum(1 << qubit for qubit, state in enumerate(states) if abs(state[1]) > 0.5))] = 1
        return amplitudes

    def steps(self, gates):
        """The gates, collected into steps on two qubits: the pairs, and the gates of every step."""
        collected = collect_steps(gates, {qubit: qubit for qubit in range(self.number_of_qubits)})
        return [(step.groups if len(step.groups) == 2 else (step.groups[0], (step.groups[0] + 1) % self.number_of_qubits), step.gates)
                for step in collected]

    def matrix(self, pair, gates):
        key = tuple((id(gate.matrix), tuple(pair.index(qubit) for qubit in gate.qubits)) for gate in gates)
        if key not in self.known_matrices:
            self.known_matrices[key] = product_of_gates(gates, lambda qubits: [pair.index(qubit) for qubit in qubits], 4)
        return self.known_matrices[key]

    def apply(self, amplitudes, gates):
        steps = self.steps(gates)
        if steps:
            matrices = np.array([self.matrix(pair, gates_of_step) for pair, gates_of_step in steps])
            self.basis.apply(amplitudes, [pair for pair, _ in steps], matrices, number_of_threads())

    def expectation_values(self, strings, times):
        """The expectation value of every Pauli string (columns) after every time (rows). The times increase."""
        gates, amplitudes, done, values = self.expectation.evolution.gates, self.initial_amplitudes(), 0, []
        flips, signs = masks(strings)
        for time in times:
            start = done
            while done < len(gates) and gates[done].time <= time + self.expectation.evolution.time_tolerance:
                done += 1
            self.apply(amplitudes, gates[start:done])
            values.append(self.basis.expectation_values(amplitudes, flips, signs, number_of_threads()))
        return np.array(values).reshape(len(values), len(strings))

    def derivative(self, observable, perturbation_matrices):
        """d<observable>/d(strength) at the end of the evolution, when `strength * perturbation` is added to the Hamiltonian. The state and
        observable|state> are carried back together, and every step adds its share."""
        threads, state = number_of_threads(), self.initial_amplitudes()
        self.apply(state, self.expectation.evolution.gates)
        strings = [string for string in observable.terms if string]
        backward = self.basis.apply_strings(state, *masks(strings), [observable.terms[string].real for string in strings], threads)
        total = 0.0
        for pair, gates in reversed(self.steps(self.expectation.evolution.gates)):
            places, inverse = lambda qubits, pair=pair: [pair.index(qubit) for qubit in qubits], self.matrix(pair, gates).conj().T
            change = derivative_of_product(gates, places, 4, perturbation_matrices)
            if change is not None:
                total += 2 * float(np.sum(change @ inverse * self.basis.transition_matrix(backward, state, *pair, threads)).real)
            for amplitudes in (state, backward):
                self.basis.apply(amplitudes, [pair], inverse[None], threads)
        return total


def derivative(expectation, perturbation, perturbation_matrices, memory_limit):
    """The derivative of a whole expectation value, for this order of the gates. A sector with a fixed number of ones is enough if the observable
    or the perturbation conserves this number: the parts that leave the sector do not contribute."""
    keep_all = not (conserves_ones(expectation.observable) or conserves_ones(perturbation))
    return StateVector(expectation, keep_all, memory_limit=memory_limit).derivative(expectation.observable, perturbation_matrices)


def size_of(initial_state, gates):
    """The number of amplitudes, and the memory for them."""
    ones, qubits = conserved_ones(initial_state, gates), max(2, initial_state.number_of_qubits)
    return 2 ** qubits if ones < 0 else comb(qubits, ones), bytes_needed(qubits, ones)


def bytes_needed(qubits, ones, states=1):
    """Memory for complete states with a fixed number of ones (-1: any), with the tables that say where their blocks are."""
    if qubits > MAX_QUBITS:
        return np.inf
    high_bits = max(0, qubits - BITS_OF_A_BLOCK)
    amplitudes = 2 ** qubits if ones < 0 else comb(qubits, ones)
    blocks = 2 ** high_bits if ones < 0 else sum(comb(high_bits, high_ones) for high_ones in range(max(0, ones - BITS_OF_A_BLOCK), ones + 1))
    return states * BYTES_PER_AMPLITUDE * amplitudes + BYTES_PER_BLOCK * blocks + 8 * min(2 ** high_bits, amplitudes)


def conserved_ones(initial_state, gates):
    """The number of ones, if the initial state has a definite one and every gate conserves it; otherwise -1."""
    bits = np.array([np.abs(state) for state in initial_state.single_qubit_states]).reshape(-1, 2)
    if np.minimum(bits[:, 0], bits[:, 1]).max(initial=0) > 1e-14:
        return -1
    if not all(matrix_conserves_ones(matrix) for matrix in {id(gate.matrix): gate.matrix for gate in gates}.values()):
        return -1
    return int((bits[:, 1] > 0.5).sum())


def matrix_conserves_ones(matrix):
    ones = ONES[:len(matrix)]
    return not np.abs(matrix[ones[:, None] != ones[None, :]]).max(initial=0) > 1e-14 * np.abs(matrix).max()


def conserves_ones(operator):
    """Whether the operator conserves the number of ones. For strings on more than two qubits, only those without X and Y are recognized."""
    parts = {}
    for string, coefficient in operator.terms.items():
        parts.setdefault(tuple(qubit for qubit, _ in string), {})[string] = coefficient
    return all(matrix_conserves_ones(type(operator)(terms).matrix(qubits)) if len(qubits) <= 2 else
               all(letter == "Z" for string in terms for _, letter in string) for qubits, terms in parts.items() if qubits)


def masks(strings):
    """For every Pauli string, the bits that it flips (X, Y) and those that give a sign (Y, Z)."""
    return ([sum(1 << qubit for qubit, letter in string if letter in letters) for string in strings] for letters in ("XY", "YZ"))
