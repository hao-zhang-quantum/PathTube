"""The averaging engine: some worldlines are kept as quantum states, and random signs take the place of all others.

A kept worldline feels another one through X, Y and Z of that qubit in the coupling between them. In a circuit that scrambles, these are as good
as random. Every one of them is replaced by a sign, +1 or -1, whose mean is the expectation value that it has while the qubits are not
entangled. A gate and its inverse in an echo get the same signs. What remains is a circuit on the kept worldlines. It is simulated exactly, and
the value is the average over several draws of the signs.

Which worldlines to keep is found out by trying: starting from the few that connect the observable with what was inserted into an echo, those
are added that change the value most. Before a value is accepted, many more are tried at once. If the complete state of the kept worldlines no
longer fits into memory, configurations are selected at random as well (random_selection.py).
"""
from dataclasses import dataclass

import numpy as np

from .evolution import Evolution
from .operators import Operator, ProductState
from .pauli_strings import value_and_error
from .random_selection import TwoCopies
from .state_vector import StateVector, TooLarge, bytes_needed
from .worldlines import PAIRS, PAULIS, Worldlines

DRAWS = 16                       # for a comparison, and at least for a value
DRAWS_OF_LARGE_CIRCUITS = 8      # the values scatter less when more worldlines are kept
MOST_DRAWS = 256
FEWEST_WORLDLINES = 4
GROWTH = 2                       # worldlines that are added at once
MOST_WORLDLINES_FOR_TRYING = 14  # above this number, the order found so far is used
MOST_WORLDLINES_AT_ONCE = 20     # in the last look at others before a value is accepted
GROWTH_WITHOUT_TRYING = 4
SHARE_OF_THE_DRAWS = 0.5         # part of the target error that the scatter between the draws may use up


class RandomSigns:
    """The signs for all couplings of a set of worldlines."""

    def __init__(self, worldlines, seed=0):
        self.worldlines, self.seed = worldlines, seed
        events = [abs(gate.origin) for gate, _, _ in worldlines.pieces]
        self.row = {event: row for row, event in enumerate(dict.fromkeys(events))}
        self.means = self._means()

    def _means(self):
        """The expectation values of X, Y and Z of the two worldlines of every coupling, when it acts for the first time. The state is taken to be
        a product before every gate, and becomes mixed when the gate entangles."""
        means, seen = np.zeros((len(self.row), 2, 3)), set()
        states = [np.outer(state, np.conj(state)) for state in self.worldlines.problem.initial_state.single_qubit_states]
        for gate, lines, coupling in self.worldlines.pieces:
            if coupling is None:
                states[lines[0]] = gate.matrix @ states[lines[0]] @ gate.matrix.conj().T
                continue
            first, last = (coupling.before, coupling.after) if gate.origin > 0 else (
                [matrix.conj().T for matrix in coupling.after], [matrix.conj().T for matrix in coupling.before])
            pair = [matrix @ states[line] @ matrix.conj().T for matrix, line in zip(first, lines)]
            row = self.row[abs(gate.origin)]
            if row not in seen:
                seen.add(row)
                means[row] = np.einsum("kab,sba->sk", PAULIS, np.array(pair)).real
            joint = coupling_matrix(coupling.angles if gate.origin > 0 else -coupling.angles)
            joint = (joint @ np.kron(*pair) @ joint.conj().T).reshape(2, 2, 2, 2)
            for line, matrix, state in zip(lines, last, (np.einsum("abcb->ac", joint), np.einsum("abac->bc", joint))):
                # Both traces are the product of the two traces before, so rounding errors in them would double with every gate.
                states[line] = matrix @ state @ matrix.conj().T / np.trace(state).real
        return means

    def draw(self, number, biased=True):
        """The signs of draw `number`: one for every coupling, worldline and letter. They do not depend on which worldlines are kept."""
        uniform = np.random.default_rng([self.seed, number]).random(self.means.shape)
        return np.where(2 * uniform < 1 + self.means * biased, 1, -1)


def coupling_matrix(angles):
    matrix = np.eye(4)
    for angle, pair in zip(angles, PAIRS):
        matrix = matrix @ (np.cos(angle) * np.eye(4) + 1j * np.sin(angle) * pair)
    return matrix


class KeptWorldlines:
    """The circuit on some of the worldlines."""

    def __init__(self, signs, kept):
        self.signs, worldlines = signs, signs.worldlines
        self.kept, self.pieces, self.adjoints = kept, [], {}
        number = {line: index for index, line in enumerate(kept)}
        for gate, lines, coupling in worldlines.pieces:
            inside = [side for side, line in enumerate(lines) if line in number]
            if coupling is None or len(inside) == 2:
                if inside:
                    matrix = gate.matrix if coupling is None else coupling.matrix if gate.origin > 0 else self._adjoint(coupling.matrix)
                    self.pieces.append((gate.changed(matrix=matrix, qubits=tuple(number[line] for line in lines), generator=None), None))
            elif inside and coupling.strength > 0:
                self.pieces.append((gate.changed(qubits=(number[lines[inside[0]]],), generator=None),
                                    (coupling, inside[0], signs.row[abs(gate.origin)])))
            elif inside:
                matrix = coupling.with_signs(inside[0], (0, 0, 0))
                self.pieces.append((gate.changed(matrix=matrix if gate.origin > 0 else self._adjoint(matrix),
                                                 qubits=(number[lines[inside[0]]],), generator=None), None))
        problem = worldlines.problem
        self.observable = Operator({tuple(sorted((number[worldlines.line_at_end[qubit]], letter) for qubit, letter in string)): coefficient
                                    for string, coefficient in problem.observable.terms.items()})
        self.initial_state = ProductState([problem.initial_state.single_qubit_states[line] for line in kept])
        self.is_exact = all(replaced is None for _, replaced in self.pieces)
        self.duration = problem.evolution.duration

    def _adjoint(self, matrix):
        """Equal gates keep sharing one matrix."""
        if id(matrix) not in self.adjoints:
            self.adjoints[id(matrix)] = matrix, matrix.conj().T
        return self.adjoints[id(matrix)][1]

    def problem(self, make_problem, signs):
        """The expectation value with these signs."""
        gates = []
        for gate, replaced in self.pieces:
            if replaced is not None:
                coupling, side, row = replaced
                matrix = coupling.with_signs(side, signs[row, 1 - side].tolist())
                gate = gate.changed(matrix=matrix if gate.origin > 0 else self._adjoint(matrix))
            gates.append(gate)
        return make_problem(self.observable, self.initial_state, Evolution(gates, self.duration))


@dataclass
class Average:
    """The value with some worldlines kept, the mean over the draws. `change` is the one since fewer were kept, `bias` the one if the signs have
    no bias, `omitted` the influence of the other worldlines, and `least_scatter` that of one draw according to everything else that is known."""
    kept: list
    values: np.ndarray
    change: float = 0.0
    bias: float = 0.0
    omitted: float = 0.0
    least_scatter: float = 0.0

    @property
    def worldline_error(self):
        return self.change + self.bias + self.omitted

    @property
    def value(self):
        return float(self.values.mean())

    @property
    def statistical_error(self):
        """Two standard errors."""
        scatter = float(self.values.std(ddof=1)) if len(self.values) > 1 else 0.0
        return 2 * max(scatter, self.least_scatter) / np.sqrt(len(self.values))

    @property
    def error(self):
        return self.worldline_error + self.statistical_error


class Averaging:
    """The averaging engine for one expectation value. All values are kept, so that larger calculations continue the smaller ones."""

    def __init__(self, expectation, memory_limit, max_configurations=None, seed=0, random_draws=None):
        self.make_problem, self.memory_limit, self.max_configurations, self.seed = type(expectation), memory_limit, max_configurations, seed
        self.random_draws, self.updates, self.most_updates = random_draws, 0.0, np.inf          # updates: amplitudes times gates so far
        self.worldlines = Worldlines(expectation)
        self.signs = RandomSigns(self.worldlines, seed)
        self.largest = max((qubits for qubits in range(1, 63) if bytes_needed(qubits, -1) <= memory_limit), default=0)
        self.known = {}                  # {(kept worldlines, whether the signs are biased): values of the draws so far}
        self.scatter = {}                # {(kept worldlines, whether the signs are biased): expected from the random selection}
        self.circuits = {}               # {kept worldlines: KeptWorldlines}
        self.influence = {}              # of every worldline that is not kept, and of pairs, when they were last tried
        self.history, self.strings = [], None

    def circuit(self, kept):
        key = tuple(sorted(kept))
        if key not in self.circuits:
            self.circuits[key] = KeptWorldlines(self.signs, key)
            self.circuits[key].copies = TwoCopies(self.memory_limit, self.max_configurations) if len(key) > self.largest else None
        return self.circuits[key]

    def values(self, kept, draws, biased=True):
        """The values of the first draws. The same draw has the same signs for every set of worldlines."""
        key = tuple(sorted(kept)), biased
        values = self.known.setdefault(key, [])
        if len(values) >= draws:
            return np.array(values[:draws])
        circuit = self.circuit(kept)
        while len(values) < (1 if circuit.is_exact and circuit.copies is None else draws):
            problem = circuit.problem(self.make_problem, self.signs.draw(len(values), biased))
            self.updates += 2.0 ** min(len(kept), self.largest) * len(problem.evolution.gates)
            if circuit.copies is not None:
                values.append(circuit.copies.value(problem, np.random.default_rng([self.seed, len(values), 1])))
                self.scatter[key] = max(self.scatter.get(key, 0.0), circuit.copies.scatter)
                continue
            problem = problem.reduced()[0]
            coefficients = np.array([problem.observable.terms[string].real for string in problem.observable.terms])
            values.append(float(StateVector(problem).expectation_values(list(problem.observable.terms), [problem.evolution.duration])[0]
                                @ coefficients))
        return np.array(values[:draws] if len(values) >= draws else values[:1] * draws)

    def fixed(self, starting_qubits):
        """The value with the worldlines that start in these qubits. Those that cannot influence the observable are ignored."""
        worldlines = self.worldlines
        kept = [line for line in worldlines.ranking if worldlines.qubits[line] in starting_qubits]
        missing = [worldlines.qubits[line] for line in worldlines.first if line not in kept]
        if missing:
            raise ValueError(f"kept_worldlines must contain the worldlines of the observable and of the operators that were inserted into an echo; "
                             f"those that start in the qubits {missing} are missing")
        if worldlines.connection(kept) is None:
            raise ValueError("kept_worldlines must also contain worldlines that connect the operators in the echo with the observable, for example "
                             f"those that start in the qubits {[worldlines.qubits[line] for line in worldlines.connected]}")
        fewer = kept[:-GROWTH]
        average = self.measure(kept, fewer if fewer and worldlines.connection(fewer) is not None else None)
        self.look_further(average)
        return average

    def measure(self, kept, before=None):
        """The value with these worldlines kept, compared with a smaller set and with signs that have no bias."""
        draws = DRAWS if len(kept) <= MOST_WORLDLINES_FOR_TRYING else DRAWS_OF_LARGE_CIRCUITS
        circuit = self.circuit(kept)
        if circuit.is_exact and self.random_draws:       # there is nothing to compare, so no other draws are needed
            draws = min(draws, self.random_draws)
        values = self.values(kept, draws)
        if circuit.is_exact:
            average = Average(kept, values[:1] if circuit.copies is None else values)
        else:
            self.try_others(kept)
            change = np.inf if before is None else float(abs((values - self.values(before, draws)).mean()))
            bias = float(abs((values - self.values(kept, draws, biased=False)).mean()))
            average = Average(kept, values, change, bias)
        average.least_scatter = self.least_scatter(kept)
        average.omitted = self.omitted(average)
        self.history.append((len(kept), average.value, float(average.error)))
        return average

    def least_scatter(self, kept):
        """Of one draw: from all draws so far, also if only a few of them are used for the value, and from the random selection."""
        key = tuple(sorted(kept)), True
        return max(self.scatter.get(key, 0.0), float(np.std(self.known[key], ddof=1)) if len(self.known[key]) > 1 else 0.0)

    def effort(self, number):
        """The updates that a value with this number of worldlines takes, and the trials of the others."""
        trials = DRAWS * (len(self.worldlines) - number) * 2.0 ** (number + 1) if number <= MOST_WORLDLINES_FOR_TRYING - GROWTH else 0
        return len(self.worldlines.pieces) * (2 * DRAWS_OF_LARGE_CIRCUITS * 2.0 ** min(number, self.largest) + trials)

    def try_others(self, kept, pairs=False):
        """How much the value changes if one more worldline is kept, and what two that are coupled to each other add to that together. If many
        are kept already, this is found out with the most important of them."""
        most = min(MOST_WORLDLINES_FOR_TRYING, self.largest - 1) - GROWTH
        if len(kept) > most:
            if most < 1 or self.influence or self.worldlines.connection(kept[:most]) is None:
                return
            kept = kept[:most]
        values, left = self.values(kept, DRAWS), [line for line in range(len(self.worldlines)) if line not in kept]
        self.influence = {(line,): self.values(kept + [line], DRAWS) - values for line in left}
        if pairs or len(kept) == most:
            coupled = [(a, b) for a, b in np.argwhere(np.triu(self.worldlines.weights) > 0).tolist() if a in left and b in left]
            self.influence |= {(a, b): self.values(kept + [a, b], DRAWS) - values - self.influence[a,] - self.influence[b,] for a, b in coupled}
        self.circuits = {}               # they take memory in long evolutions

    def omitted(self, average):
        """The influence of what is not kept, from the last time when it was tried. If the largest Pauli strings, which act on all worldlines,
        give a different value, it is at least the difference."""
        if self.circuit(average.kept).is_exact:
            return 0.0
        self.strings = self.strings or value_and_error(self.worldlines.problem)
        difference, doubt = abs(self.strings[0] - average.value), self.strings[1]
        tried = np.sqrt(sum(change.mean() ** 2 for lines, change in self.influence.items() if not set(lines).intersection(average.kept)))
        return float(max(tried, difference + doubt) if difference > doubt + average.statistical_error else tried)

    def most_influential(self, kept):
        """The other worldlines, the one with the largest influence on its own or in a pair first."""
        largest = {}
        for lines, change in self.influence.items():
            for line in lines:
                largest[line] = max(largest.get(line, 0.0), round(float((change ** 2).mean()), 12))
        return sorted((line for line in self.worldlines.ranking if line not in kept), key=lambda line: -largest.get(line, 0.0))

    def look_further(self, average):
        """Before a value is accepted, try pairs, and many more worldlines at once: where the entanglement is strong, several of them can matter
        together although none of them does alone. Returns the larger set if it says more than the single ones. If the larger set does not fit into
        memory, not even in pieces, the influence of what is not kept is unknown."""
        kept = average.kept
        if self.circuit(kept).is_exact:
            return None
        self.try_others(kept, pairs=True)
        average.omitted = self.omitted(average)
        more = kept + self.most_influential(kept)[:max(0, MOST_WORLDLINES_AT_ONCE - len(kept))]
        draws = DRAWS if len(more) <= MOST_WORLDLINES_FOR_TRYING else DRAWS_OF_LARGE_CIRCUITS
        try:
            beyond = float(abs((self.values(more, draws) - self.values(kept, draws)).mean())) if len(more) > len(kept) else 0.0
            beyond += 2 * self.scatter.get((tuple(sorted(more)), True), 0.0) / draws ** 0.5
        except TooLarge:
            beyond, more = np.inf, kept
        if len(more) > len(kept) and np.isinf(average.change):
            average.change = 0.0                         # the comparison with the larger set replaces the one with a smaller set
        found = more if beyond > average.omitted and len(more) > len(kept) else None
        average.omitted = max(average.omitted, beyond)
        self.history[-1] = len(kept), average.value, float(average.error)
        return found

    def grow(self, target_error, most_worldlines=None, most_updates=np.inf):
        """Add worldlines until the error is below the target, up to the given number and the given effort."""
        worldlines, limit, self.most_updates = self.worldlines, min(most_worldlines or self.largest, len(self.worldlines)), most_updates
        if len(worldlines.connected) > limit:
            raise TooLarge(f"the observable and the operators that were inserted into an echo are connected by {len(worldlines.connected)} "
                           f"worldlines, more than the {limit} that can be kept")
        kept = worldlines.ranking[:max(len(worldlines.connected), min(FEWEST_WORLDLINES, limit))]
        average, further = self.measure(kept), None
        while True:
            if target_error and average.worldline_error <= (1 - SHARE_OF_THE_DRAWS) * target_error:
                self.draw_more(average, SHARE_OF_THE_DRAWS * target_error)
            growth = GROWTH if len(kept) < MOST_WORLDLINES_FOR_TRYING else GROWTH_WITHOUT_TRYING
            if self.updates + self.effort(len(kept) + growth) > most_updates:
                limit = len(kept)
            if average.error <= target_error or len(kept) == limit:
                further = self.look_further(average)
                if average.error <= target_error or len(kept) == limit:
                    return average
            before, kept = kept, (further or kept + self.most_influential(kept)[:growth])[:limit]
            try:
                average, further = self.measure(kept, before), None
            except TooLarge:                             # the circuit does not fall into a few pieces that fit into memory
                if not target_error:
                    raise
                kept, limit = before, len(before)

    def draw_more(self, average, statistical_error=0.0, draws=None):
        """Add draws until the statistical error is small enough or the effort too large, or take a given number of draws."""
        if len(average.values) > 1 and draws:
            average.values = self.values(average.kept, draws)
        while not draws and 1 < len(average.values) < MOST_DRAWS and average.statistical_error > statistical_error:
            wanted = len(average.values) * min(4, max(1.1, 1.1 * (average.statistical_error / statistical_error) ** 2))
            possible = (self.most_updates - self.updates) / (2.0 ** min(len(average.kept), self.largest) * len(self.worldlines.pieces))
            wanted = int(min(np.ceil(wanted), MOST_DRAWS, len(average.values) + max(0, possible)))
            if wanted == len(average.values):
                break
            average.values = self.values(average.kept, wanted)
            average.least_scatter = self.least_scatter(average.kept)
        if self.history:
            self.history[-1] = len(average.kept), average.value, float(average.error)


def parts_of_the_observable(expectation):
    """One expectation value for every set of qubits on which terms of the observable act."""
    terms = {}
    for string, coefficient in expectation.observable.terms.items():
        if string:
            terms.setdefault(tuple(qubit for qubit, _ in string), {})[string] = coefficient
    return [type(expectation)(Operator(part), expectation.initial_state, expectation.evolution) for part in terms.values()]
