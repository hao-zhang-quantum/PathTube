"""A second initial state, which shows whether something is missing that the given one does not show.

Around the observable nothing may happen in the given state until something arrives from far away. In the second state, neighbouring qubits point in
different directions, so that something happens everywhere from the beginning."""
import numpy as np

from .operators import ProductState

LONG_PRODUCT = 3                 # Pauli matrices in a term, from which on the state is adapted to it
SMALL_FRACTION = 1 / 3           # a long product has decayed below this
ROUNDING = 1e-12


def generic_state(state, gates, observable=None):
    """A product state of the same qubits in which neighbours, joined by a two-qubit gate, always point in different directions, none of them
    special. No symmetry or conserved quantity keeps such a state at rest. The expectation value of a long product of Pauli matrices would be almost
    zero in it, and say nothing. The qubits of long terms of the observable are therefore turned towards the axes of these, until it is about 1/3. If
    two such terms do not agree on an axis, the one with the larger coefficient decides."""
    neighbours, colours = {}, []
    for qubits in {gate.qubits for gate in gates if len(gate.qubits) == 2}:
        neighbours.setdefault(max(qubits), set()).add(min(qubits))
    for qubit in range(state.number_of_qubits):
        taken = {colours[other] for other in neighbours.get(qubit, ())}
        colours.append(next(colour for colour in range(len(taken) + 1) if colour not in taken))
    axes, longest = {}, {}
    long = [string for string in observable.terms if len(string) >= LONG_PRODUCT] if observable else []
    for string in sorted(long, key=lambda string: -abs(observable.terms[string])):
        if all(axes.get(qubit, letter) == letter for qubit, letter in string):
            axes.update(string)
            longest.update({qubit: max(longest.get(qubit, 0), len(string)) for qubit, _ in string})
    states = [direction(colour) for colour in colours]
    for qubit, letter in axes.items():
        states[qubit] = turned(states[qubit], "XYZ".index(letter), 3 ** (-1 / longest[qubit]))
    return ProductState(states, state.lattice)


def turned(state, axis, least):
    """The state of a qubit, turned towards one of the axes, in the direction in which it points already, if its component is smaller."""
    coherence = 2 * np.conj(state[0]) * state[1]
    vector = np.array([coherence.real, coherence.imag, abs(state[0]) ** 2 - abs(state[1]) ** 2])
    if abs(vector[axis]) < least:
        component, vector[axis] = np.copysign(least, vector[axis]), 0
        vector *= np.sqrt(1 - least ** 2) / np.linalg.norm(vector)
        vector[axis] = component
    return np.array([np.sqrt((1 + vector[2]) / 2), np.sqrt((1 - vector[2]) / 2) * np.exp(1j * np.arctan2(vector[1], vector[0]))])


def direction(number):
    """The state of a qubit that points in one of many directions spread over the sphere."""
    height, angle = 1 - 2 * ((number + 0.5) * 0.6180339887 % 1), 0.5 + 2.4 * number
    return np.array([np.sqrt((1 + height) / 2), np.sqrt((1 - height) / 2) * np.exp(1j * angle)])


def hidden_changes(products, coefficients):
    """What the changes of the value from one family of windows to the next do not show, for every time, because long products have decayed.
    `products` are the expectation values of these for every family, product, and time.

    Once little is left of a product, what arrives from outside makes only a small change. Each product is therefore taken by itself, and its change
    is divided by the fraction that is left of it. At the beginning a product is about 1/3 or more. One that passes through zero comes back later."""
    largest = np.maximum.accumulate(np.abs(products[-1])[:, ::-1], axis=1)[:, ::-1]
    left = np.clip(largest / (SMALL_FRACTION * np.maximum(largest[:, :1], 1 / 3)), ROUNDING, 1)
    changes = np.abs(np.diff(products, axis=0))
    return np.einsum("p,fpt->ft", np.abs(coefficients), np.minimum(changes / left, 2) - np.minimum(changes, 2))
