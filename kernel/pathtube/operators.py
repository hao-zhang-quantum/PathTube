"""Qubits and the operators that act on them.

An Operator is a sum of Pauli strings with coefficients. It is built from the single-qubit operators of a Qubits object with +, -, * and
numbers, in the way it is written on paper:

    qubits = Qubits(12)
    hamiltonian = -sum(qubits.pauli_z[i] * qubits.pauli_z[i + 1] for i in range(11)) - 1.05 * sum(qubits.pauli_x)
"""
import itertools
from collections.abc import Sequence
from numbers import Number

import numpy as np

from .lattice import SquareLattice

PAULI_MATRICES = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}

# product of two Pauli matrices: (first, second) -> (phase, result)
PAULI_PRODUCTS = {("X", "Y"): (1j, "Z"), ("Y", "Z"): (1j, "X"), ("Z", "X"): (1j, "Y"),
                  ("Y", "X"): (-1j, "Z"), ("Z", "Y"): (-1j, "X"), ("X", "Z"): (-1j, "Y")}

ROUNDING = 1e-15                 # a sum that is smaller than this, in units of its terms, is zero up to rounding errors


class Operator:
    """A sum of Pauli strings. `terms` maps a string, written as ((qubit, "X"), (qubit, "Z"), ...) with increasing qubits, to its
    coefficient. The empty string () is the identity."""

    def __init__(self, terms=None):
        if not np.all(np.isfinite(list((terms or {}).values()))):
            raise ValueError("the coefficients of an operator must be finite numbers")
        self.terms = {string: complex(c) for string, c in (terms or {}).items() if c != 0}

    def __add__(self, other):
        return sum_of_terms(itertools.chain(self.terms.items(), as_operator(other).terms.items()))

    def __mul__(self, other):
        if isinstance(other, Number):
            return Operator({string: other * c for string, c in self.terms.items()})
        if not isinstance(other, Operator):
            return NotImplemented
        products = ((multiply_strings(left, right), left_coefficient * right_coefficient) for (left, left_coefficient), (right, right_coefficient)
                    in itertools.product(self.terms.items(), other.terms.items()))
        return sum_of_terms((string, phase * coefficient) for (phase, string), coefficient in products)

    __radd__ = __add__

    def __rmul__(self, number):
        return self * number

    def __truediv__(self, number):
        return self * (1 / number)

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-as_operator(other))

    def __rsub__(self, other):
        return as_operator(other) - self

    def adjoint(self):
        return Operator({string: c.conjugate() for string, c in self.terms.items()})

    def is_hermitian(self, tolerance=1e-12):
        return all(abs(c.imag) <= tolerance * self.size() for c in self.terms.values())

    def size(self):
        """The sum of the absolute values of the coefficients. No expectation value is larger."""
        return sum(map(abs, self.terms.values()))

    def support(self):
        """The qubits on which the operator acts, in increasing order."""
        return tuple(sorted({qubit for string in self.terms for qubit, _ in string}))

    def matrix(self, qubits=None):
        """Dense matrix on the given qubits (default: the support), the first qubit being the most significant."""
        qubits = self.support() if qubits is None else tuple(qubits)
        total = np.zeros((2 ** len(qubits), 2 ** len(qubits)), dtype=complex)
        for string, coefficient in self.terms.items():
            letters, product = dict(string), np.ones((1, 1), dtype=complex)
            if not set(letters) <= set(qubits):
                raise ValueError(f"the operator acts outside the qubits {qubits}")
            for qubit in qubits:
                product = np.kron(product, PAULI_MATRICES[letters.get(qubit, "I")])
            total += coefficient * product
        return total

    def __repr__(self):
        def text(string):
            return " ".join(f"{letter}{qubit}" for qubit, letter in string) or "1"
        shown = [f"({c.real:g}{c.imag:+g}j) {text(s)}" if c.imag else f"{c.real:g} {text(s)}" for s, c in list(self.terms.items())[:6]]
        return "Operator(" + (" + ".join(shown) or "0") + (f" + ... {len(self.terms)} terms)" if len(self.terms) > 6 else ")")


def sum_of_terms(terms):
    """The operator with the given (string, coefficient) pairs, in which strings can occur more than once and cancel."""
    totals, sizes = {}, {}
    for string, coefficient in terms:
        totals[string] = totals.get(string, 0) + coefficient
        sizes[string] = sizes.get(string, 0) + abs(coefficient)
    return Operator({string: total for string, total in totals.items() if not abs(total) <= ROUNDING * sizes[string]})


def multiply_strings(left, right):
    phase, letters = 1, dict(left)
    for qubit, letter in right:
        if qubit not in letters:
            letters[qubit] = letter
        elif letters[qubit] == letter:
            del letters[qubit]
        else:
            factor, letters[qubit] = PAULI_PRODUCTS[letters[qubit], letter]
            phase *= factor
    return phase, tuple(sorted(letters.items()))


def as_operator(value):
    if isinstance(value, Operator):
        return value
    if isinstance(value, Number):
        return Operator({(): value})
    raise TypeError(f"expected an operator or a number, got {type(value).__name__}")


class PauliFamily(Sequence):
    """pauli_z[i] is the Pauli Z operator of qubit i, and pauli_z[row, column] that of a lattice site. The family
    and slices of it, pauli_z[:4], can be summed over."""

    def __init__(self, letter, number_of_qubits, lattice=None):
        self.letter, self.number_of_qubits, self.lattice = letter, number_of_qubits, lattice

    def __len__(self):
        return self.number_of_qubits

    def __getitem__(self, qubit):
        if isinstance(qubit, slice):
            return [self[index] for index in range(self.number_of_qubits)[qubit]]
        if isinstance(qubit, tuple):
            if self.lattice is None:
                raise TypeError("rows and columns are only available for qubits on a lattice: Qubits(SquareLattice(6, 6))")
            qubit = self.lattice.site(*qubit)
        if not 0 <= qubit < self.number_of_qubits:
            raise IndexError(f"qubit {qubit} is not among the {self.number_of_qubits} qubits")
        return Operator({((int(qubit), self.letter),): 1})


class Qubits:
    """A register of qubits, numbered from 0. Give the number of qubits, or the lattice on whose sites they are."""

    def __init__(self, number_of_qubits_or_lattice):
        given = number_of_qubits_or_lattice
        self.lattice = given if isinstance(given, SquareLattice) else None
        self.number_of_qubits = len(given) if self.lattice else int(given)
        self.pauli_x, self.pauli_y, self.pauli_z = (PauliFamily(letter, self.number_of_qubits, self.lattice) for letter in "XYZ")

    def __len__(self):
        return self.number_of_qubits

    def all_zeros(self):
        return self.product_state([[1, 0]] * self.number_of_qubits)

    def computational_basis_state(self, bits):
        """The state |bits>, given as a string such as "0101" or as a sequence of 0 and 1. The first one belongs to qubit 0."""
        values = [{"0": 0, "1": 1}.get(bit, -1) if isinstance(bit, str) else bit for bit in bits]
        if any(value != 0 and value != 1 for value in values):
            raise ValueError("the bits of a computational basis state are 0 or 1")
        return self.product_state([[1, 0] if value == 0 else [0, 1] for value in values])

    def neel_state(self):
        """Neighbours opposite, qubit 0 in |0>."""
        parity = (lambda qubit: sum(self.lattice.position(qubit)) % 2) if self.lattice else (lambda qubit: qubit % 2)
        return self.computational_basis_state([parity(qubit) for qubit in range(self.number_of_qubits)])

    def product_state(self, single_qubit_states):
        states = [np.asarray(state, dtype=complex) for state in single_qubit_states]
        if len(states) != self.number_of_qubits or any(state.shape != (2,) for state in states):
            raise ValueError("a product state needs one vector of two amplitudes for every qubit")
        if not all(0 < np.linalg.norm(state) < np.inf for state in states):
            raise ValueError("the state of a qubit must not be zero, and its amplitudes must be finite")
        return ProductState([state / np.linalg.norm(state) for state in states], self.lattice)


class ProductState:
    """An initial state without entanglement: one normalized vector of two amplitudes per qubit."""

    def __init__(self, single_qubit_states, lattice=None):
        self.single_qubit_states, self.lattice = single_qubit_states, lattice
        self.number_of_qubits = len(single_qubit_states)
        if any(np.shape(state) != (2,) or not abs(np.linalg.norm(state) - 1) < 1e-6 for state in single_qubit_states):
            raise ValueError("every qubit needs a normalized vector of two amplitudes; qubits.product_state() normalizes them")

def generic_state(state, gates):
    """A product state of the same qubits in which neighbours, joined by a two-qubit gate, always point in different directions, none of them
    special. No symmetry or conserved quantity keeps such a state at rest."""
    neighbours, colours = {}, []
    for qubits in {gate.qubits for gate in gates if len(gate.qubits) == 2}:
        neighbours.setdefault(max(qubits), set()).add(min(qubits))
    for qubit in range(state.number_of_qubits):
        taken = {colours[other] for other in neighbours.get(qubit, ())}
        colours.append(next(colour for colour in range(len(taken) + 1) if colour not in taken))
    return ProductState([direction(colour) for colour in colours], state.lattice)


def direction(number):
    """The state of a qubit that points in one of many directions spread over the sphere."""
    height, angle = 1 - 2 * ((number + 0.5) * 0.6180339887 % 1), 0.5 + 2.4 * number
    return np.array([np.sqrt((1 + height) / 2), np.sqrt((1 - height) / 2) * np.exp(1j * angle)])
