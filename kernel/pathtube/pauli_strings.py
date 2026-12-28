"""A look at an expectation value from the side of the observable, with all qubits.

Going back in time, the observable becomes a sum of Pauli strings. Only those with the largest coefficients are followed. In most circuits their
number grows so fast that this says little, but close to Clifford circuits a few strings carry nearly everything, on however many qubits they act.
The averaging engine cannot see such a string if one of its worldlines is not kept, so it compares its value with this one.
"""
from collections import Counter

import numpy as np

from .operators import PAULI_MATRICES

LETTERS = "IXYZ"
STRINGS = 4096
LEAST_SHARE = 0.5                        # of the squared coefficients; with less, nothing is said
SAFETY = 4                               # the error of the value, in units of its change since a quarter of the strings were followed


def value_and_error(expectation):
    """The value from the largest strings and its error, which is infinite if a quarter of them already say nothing."""
    before, *errors = largest_strings(expectation, STRINGS // 4)
    if np.isinf(errors).any():
        return before, np.inf
    value, returning, others = largest_strings(expectation)
    return value, returning + min(others, SAFETY * abs(value - before))


def largest_strings(expectation, number=STRINGS):
    """The value from the strings with the largest coefficients, and how much the others can add, in two parts. What was left out inside an echo
    comes back to the same few strings, so the lengths of these vectors of coefficients are added up. For the rest the signs are taken as random,
    and the squares are added. The errors are infinite if too much has been left out."""
    states, gates = after_the_first_gates(expectation)
    qubits, terms = len(states), (expectation.observable - expectation.constant).terms
    letters, coefficients = np.zeros((len(terms), qubits), dtype=np.int8), np.array([value.real for value in terms.values()])
    for row, string in zip(letters, terms):
        for qubit, letter in string:
            row[qubit] = LETTERS.index(letter)
    # Two strings are equal if the sums of the random numbers that belong to their letters are.
    labels = np.random.default_rng(0).integers(1 << 62, size=(qubits, 4))
    keys, matrices = labels[np.arange(qubits), letters].sum(axis=1), {}
    everything, returning, squares = float(np.sum(coefficients ** 2)), 0.0, 0.0
    for gate, echo in zip(reversed(gates), comes_back(gates)):
        places = list(gate.qubits)
        before = np.ravel_multi_index(letters[:, places].T, (4,) * len(places))
        if id(gate.matrix) not in matrices:
            matrices[id(gate.matrix)] = transfer_matrix(gate.matrix)
        parts = coefficients[:, None] * matrices[id(gate.matrix)][before]
        rows, after = np.nonzero(np.abs(parts) > 1e-14)
        new = np.array(np.unravel_index(after, (4,) * len(places))).T
        moved = keys[rows] + (labels[places, new] - labels[places, letters[rows][:, places]]).sum(axis=1)
        keys, first, which = np.unique(moved, return_index=True, return_inverse=True)
        coefficients = np.bincount(which.ravel(), parts[rows, after], keys.size)
        largest = np.argsort(-np.abs(coefficients), kind="stable")
        largest, smallest = largest[:number], largest[number:]
        left_out = float(np.sum(coefficients[smallest] ** 2))
        returning, squares = (returning + left_out ** 0.5, squares) if echo else (returning, squares + left_out)
        keys, coefficients, first = keys[largest], coefficients[largest], first[largest]
        letters = letters[rows[first]]
        letters[:, places] = new[first]
        if np.sum(coefficients ** 2) < LEAST_SHARE * everything or returning > np.sqrt(everything):
            return np.nan, np.inf, np.inf
    directions = np.array([[np.vdot(state, PAULI_MATRICES[letter] @ state).real for letter in LETTERS] for state in states])
    value = coefficients @ directions[np.arange(qubits), letters].prod(axis=1)
    return expectation.constant + float(value), returning, squares ** 0.5


def after_the_first_gates(expectation):
    """The states of the qubits when they are coupled for the first time, and the gates from then on. Going back through a single-qubit gate can
    turn one letter into three, so a layer of them would split a string on many qubits into more parts than can be followed."""
    states, coupled, gates = list(expectation.initial_state.single_qubit_states), set(), []
    for gate in expectation.evolution.gates:
        if len(gate.qubits) == 1 and gate.qubits[0] not in coupled:
            states[gate.qubits[0]] = gate.matrix @ states[gate.qubits[0]]
        else:
            coupled.update(gate.qubits)
            gates.append(gate)
    return states, gates


def comes_back(gates):
    """For every gate, the last one first, whether the strings that are left out there come together again on the way to the initial state. They do
    inside an echo. An echo begins, on this way back, with a coupling that is undone later, and lasts as long as at least half of the couplings
    passed since then will be undone."""
    ahead, waiting = Counter(gate.origin for gate in gates if len(gate.qubits) == 2), Counter()
    number, alone, answers = 0, 0, []
    for gate in reversed(gates):
        if len(gate.qubits) == 2:
            ahead[gate.origin] -= 1
            if waiting[-gate.origin]:
                waiting[-gate.origin] -= 1
                number -= 1
            elif ahead[-gate.origin] > waiting[gate.origin]:
                waiting[gate.origin] += 1
                number += 1
            else:
                alone += 1
        alone = alone if number else 0
        answers.append(0 < number >= alone)
    return answers


def transfer_matrix(matrix):
    """Row P holds the coefficients of the Pauli strings in U^dagger P U."""
    strings = [PAULI_MATRICES[letter] for letter in LETTERS]
    if len(matrix) == 4:
        strings = [np.kron(a, b) for a in strings for b in strings]
    strings = np.array(strings)
    turned = matrix.conj().T @ strings @ matrix
    return np.einsum("aij,bji->ab", turned, strings).real / len(matrix)
