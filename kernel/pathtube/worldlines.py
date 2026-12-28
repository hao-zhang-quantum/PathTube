"""Worldlines: the paths along which quantum states move through a circuit.

Every gate on two qubits is a product of single-qubit gates, a coupling exp(i (a XX + b YY + c ZZ)), and possibly a SWAP. A SWAP only moves the
states of the two qubits. So the state that starts in a qubit has a path through the circuit, its worldline, and the circuit is a set of
worldlines with couplings between them. A SWAP is taken out of a gate whenever this makes the coupling weaker.
"""
from collections import Counter

import numpy as np

from .compiler import SWAP, cancel_inverse_pairs
from .evolution import Evolution
from .operators import PAULI_MATRICES

PAULIS = np.array([PAULI_MATRICES[letter] for letter in "XYZ"])
PAIRS = np.array([np.kron(pauli, pauli) for pauli in PAULIS])                                       # XX, YY, ZZ
MAGIC = np.array([[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]]) / np.sqrt(2)      # in this basis single-qubit gates are real
PAIRS_IN_MAGIC = np.array([np.diag(MAGIC.conj().T @ pair @ MAGIC).real for pair in PAIRS])          # and XX, YY, ZZ are diagonal


class Coupling:
    """A gate on two qubits, written for the two worldlines that enter it: (after[0] x after[1]) exp(i sum angles PP) (before[0] x before[1]), up
    to a phase, and followed by a SWAP if `swaps`. `matrix` is the gate without the SWAP."""

    def __init__(self, gate_matrix):
        self.before, self.angles, self.after, self.swaps = decompose(gate_matrix)
        self.matrix = SWAP @ gate_matrix if self.swaps else gate_matrix
        strength = float((np.sin(2 * self.angles) ** 2).sum())
        self.strength = strength if strength > 1e-20 else 0.0                    # zero for a product, 3 at most
        self.known = {}

    def with_signs(self, side, signs):
        """The gate that is left on one of the two worldlines when X, Y and Z of the other one are replaced by numbers."""
        key = side, tuple(signs)
        if key not in self.known:
            matrix = self.before[side]
            for angle, sign, pauli in zip(self.angles, signs, PAULIS):
                matrix = (np.cos(angle * sign) * np.eye(2) + 1j * np.sin(angle * sign) * pauli) @ matrix
            self.known[key] = self.after[side] @ matrix
        return self.known[key]


def decompose(gate_matrix):
    """before, angles, after, swaps: see Coupling. The angles are at most pi/4."""
    in_magic = MAGIC.conj().T @ gate_matrix @ MAGIC
    symmetric, generator = in_magic.T @ in_magic, np.random.default_rng(0)
    for _ in range(100):
        # The real and the imaginary part commute, so a random combination of them has the eigenvectors of both.
        weights = generator.normal(size=2)
        combination = weights[0] * symmetric.real + weights[1] * symmetric.imag
        vectors = np.linalg.eigh((combination + combination.T) / 2)[1]
        diagonal = vectors.T @ symmetric @ vectors
        if np.abs(diagonal - np.diag(np.diag(diagonal))).max() < 1e-9:
            break
    vectors = in_standard_form(vectors, np.diag(diagonal))
    diagonal = vectors.T @ symmetric @ vectors
    if np.linalg.det(vectors) < 0:
        vectors[:, 0] *= -1
    phases = np.angle(np.diag(diagonal)) / 2
    if np.linalg.det(in_magic @ vectors @ np.diag(np.exp(-1j * phases))).real < 0:
        phases[0] += np.pi
    left = MAGIC @ in_magic @ vectors @ np.diag(np.exp(-1j * phases)) @ MAGIC.conj().T
    right = MAGIC @ vectors.T @ MAGIC.conj().T
    angles, choices = PAIRS_IN_MAGIC @ phases / 4, []
    for swaps in (False, True):                                                  # SWAP is exp(i pi/4 (XX + YY + ZZ)), up to a phase
        turns = np.round((angles - np.pi / 4 * swaps) / (np.pi / 2) - 1e-7)      # so that pi/4 is never rounded up
        rest = angles - np.pi / 4 * swaps - turns * np.pi / 2
        choices.append((round(float((np.sin(2 * rest) ** 2).sum()), 9), swaps, rest, turns))
    _, swaps, rest, turns = min(choices, key=lambda choice: choice[:2])
    for turn, pair in zip(turns, PAIRS):                                         # exp(i pi/2 XX) is a product, i XX
        if turn % 2:
            left = left @ pair
    after = factors(left)
    return factors(right), rest, after[::-1] if swaps else after, swaps


def in_standard_form(vectors, eigenvalues):
    """The same eigenvectors, chosen where the eigenvalues leave a choice: as close as possible to the unit vectors, with positive signs, and in
    a fixed order. Without this, rounding errors would decide which signs belong to which letter."""
    chosen, left = [], list(range(len(vectors)))
    while left:
        equal = [index for index in left if abs(eigenvalues[index] - eigenvalues[left[0]]) < 1e-7]
        left = [index for index in left if index not in equal]
        projector = vectors[:, equal] @ vectors[:, equal].T
        for _ in equal:
            largest = int(np.argmax(np.round(np.diag(projector), 6)))
            vector = projector[:, largest] / np.sqrt(projector[largest, largest])
            projector = projector - np.outer(vector, vector)
            chosen.append(vector)
    return np.array(sorted(chosen, key=lambda vector: (*np.round(-np.abs(vector), 6), *np.round(-vector, 6)))).T


def factors(product):
    """The two unitary factors of a Kronecker product, up to a phase."""
    left, values, right = np.linalg.svd(product.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4))
    return left[:, 0].reshape(2, 2) * np.sqrt(2), right[0].reshape(2, 2) * (values[0] / np.sqrt(2))


def number_events(gates):
    """Give every gate of an echo and its inverse the numbers n and -n, also if the echo is repeated, and all other gates numbers of their own.
    Returns the gates, and the numbers of those that were inserted into an echo."""
    height, events, numbered = {}, {}, []
    for position, gate in enumerate(gates):
        origin, direction = abs(gate.origin), 1 if gate.origin > 0 else -1
        # How often the gate has been applied and not undone. The gate that takes it from n to n + 1 is undone by the one that takes it back.
        lower = height.get(origin, 0) + min(direction, 0)
        height[origin] = height.get(origin, 0) + direction
        matrix = gate.matrix if direction > 0 else gate.matrix.conj().T
        event, first = events.setdefault((origin, lower), (len(events) + 1, matrix))
        if first is not matrix and np.abs(first - matrix).max() > 1e-9:          # not the inverse after all
            event, _ = events[position,] = len(events) + 1, matrix
        numbered.append(gate.changed(origin=direction * event))
    return numbered, inserted_numbers(numbered)


def inserted_numbers(gates):
    """The numbers of the gates that keep a coupling and its inverse from cancelling: they lie between the two, act on one of the same qubits, and
    are not undone there. It does not count whether they are undone somewhere else, as in an echo that is followed by its own inverse."""
    # Every number gets a random weight. The sum of the weights between a gate and its inverse tells which of these places need a closer look.
    weights = np.random.default_rng(0).integers(1, 1 << 62, len(gates) + 1).tolist()
    numbers, sums, last, known, inserted = {}, {}, {}, {0}, set()                                     # the first two for every qubit
    for gate in gates:
        number = gate.origin
        for qubit in gate.qubits:
            numbers.setdefault(qubit, [])
            sums.setdefault(qubit, [0])
        partner, begins = last.get(abs(number), (None, {}))
        for qubit, begin in begins.items() if partner == -number else ():
            difference = sums[qubit][-1] - sums[qubit][begin]
            if difference not in known:
                known.add(difference)
                left = Counter()
                for between in numbers[qubit][begin:]:
                    left[abs(between)] += 1 if between > 0 else -1
                inserted.update(number for number, times in left.items() if times)
        for qubit in gate.qubits:
            numbers[qubit].append(number)
            sums[qubit].append(sums[qubit][-1] + (weights[number] if number > 0 else -weights[-number]))
        if len(gate.qubits) == 2:
            last[abs(number)] = number, {qubit: len(numbers[qubit]) for qubit in gate.qubits}
    return inserted


class Worldlines:
    """The worldlines of an expectation value, after everything that cannot influence it has been removed.

    paths        {qubit in which a worldline starts: [(time, qubit), ...]}, one entry for every move
    order        the starting qubits, the most important worldline first. It begins with those of the observable and of operators that were
                 inserted into an echo, and with those that connect them. Every other one follows as soon as its couplings to those before it
                 are the strongest
    strengths    {(first, second): total strength of the couplings between two worldlines}
    """

    def __init__(self, expectation):
        numbered, inserted = number_events(expectation.evolution.gates)
        # Only adjoints cancel each other. Of three equal gates in a row the first two would, and the third one would lose its partner in the echo.
        whole = Evolution(cancel_inverse_pairs(numbered, only_adjoints=True), expectation.evolution.duration)
        self.problem, number = expectation.with_evolution(whole).reduced(on_the_way=True)
        self.qubits = list(number)                       # the qubits that matter; from here on they are numbered from 0
        self.pieces, self.couplings = [], {}
        line_at, moves, first = list(range(len(self.qubits))), [[(0.0, qubit)] for qubit in range(len(self.qubits))], []
        for gate in self.problem.evolution.gates:
            coupling, lines = None, tuple(line_at[qubit] for qubit in gate.qubits)
            if len(lines) == 2:
                coupling = self._coupling(gate)
                if coupling.swaps:
                    for qubit, line in zip(gate.qubits, lines[::-1]):
                        line_at[qubit] = line
                        moves[line].append((gate.time, qubit))
                    if gate.origin < 0:
                        lines = lines[::-1]              # in the order in which they enter the gate that is undone here
            if abs(gate.origin) in inserted:
                first += lines
            self.pieces.append((gate, lines, coupling))
        self.line_at_end = line_at
        ends = [line_at[qubit] for qubit in self.problem.observable.support()]
        self.first, self.ends, self.inserted = list(dict.fromkeys(ends + first)), ends, inserted
        self.connected = self.connection()
        self.weights = self._weights()
        self.ranking = self._ranking()
        self.paths = {self.qubits[line]: [(time, self.qubits[qubit]) for time, qubit in path] for line, path in enumerate(moves)}
        self.order = [self.qubits[line] for line in self.ranking]
        self.strengths = {(self.qubits[a], self.qubits[b]): float(self.weights[a, b]) for a, b in np.argwhere(np.triu(self.weights) > 0)}

    def __len__(self):
        return len(self.qubits)

    def __str__(self):
        moving = sum(len(path) > 1 for path in self.paths.values())
        return f"{len(self)} worldlines, {moving} of them moving; in order of importance they start in the qubits {self.order}"

    def _coupling(self, gate):
        """The decomposition of a gate, or of the gate that it undoes."""
        key = id(gate.matrix), gate.origin < 0
        if key not in self.couplings:
            self.couplings[key] = Coupling(gate.matrix.conj().T if gate.origin < 0 else gate.matrix)
        return self.couplings[key]

    def _weights(self):
        weights, counted = np.zeros((len(self), len(self))), set()
        for gate, lines, coupling in self.pieces:
            if coupling is not None and abs(gate.origin) not in counted:         # a gate and its inverse count once
                counted.add(abs(gate.origin))
                weights[lines] += coupling.strength
                weights[lines[::-1]] += coupling.strength
        return weights

    def connection(self, allowed=None):
        """The first worldlines, and the fewest others through which every inserted operator reaches the observable; None if this is impossible
        with the allowed ones."""
        allowed = set(range(len(self)) if allowed is None else allowed)
        chosen, tracks, started = list(self.first), [], set()          # a track: the best way from one operator to every worldline it has reached
        for gate, lines, coupling in self.pieces:
            if abs(gate.origin) in self.inserted:
                if lines not in started:                               # gates that are inserted together start one track on the same qubits
                    started.add(lines)
                    tracks.append({line: (0, 0.0, (line,)) for line in lines if line in allowed})
                continue
            started.clear()
            if coupling is not None and coupling.strength > 0 and allowed.issuperset(lines):
                for track in tracks:
                    before = [track.get(line) for line in lines]
                    for source, line in zip(before[::-1], lines):
                        if source is not None:
                            steps, cost, way = source
                            step = (steps + (line not in self.first), cost - np.log(coupling.strength / 3), way + (line,))
                            track[line] = min(track.get(line, step), step)
        reached = [min((track[line] for line in self.ends if line in track), default=None) for track in tracks]
        if len(allowed) == len(self):
            self.reachable = [way is not None for way in reached]
        elif any(way is None and possible for way, possible in zip(reached, self.reachable)) or not allowed.issuperset(self.first):
            return None
        return list(dict.fromkeys(chosen + [line for way in reached if way is not None for line in way[2]]))

    def _ranking(self):
        chosen, left = list(self.connected), set(range(len(self))) - set(self.connected)
        attached, total = self.weights[:, chosen].sum(axis=1), self.weights.sum(axis=1)
        while left:
            # Of equal ones, first the neighbour of the most important worldline, so that they are taken from all sides.
            nearest = np.argmax(self.weights[:, chosen] > 0, axis=1)
            following = max(left, key=lambda line: (round(attached[line], 9), -nearest[line], round(total[line], 9), -line))
            chosen.append(following)
            left.remove(following)
            attached += self.weights[:, following]
        return chosen
