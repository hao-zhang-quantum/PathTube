"""Linked clusters: the expectation value on a large lattice from exact calculations on small windows of it.

Correlations spread at a finite speed, so for a while a local observable does not notice how large the lattice is. The value on the whole
lattice is put together from all windows of one shape, minus the overlaps of neighbouring windows. This is exact up to the correlations that
do not fit into a window, and the change with the window shape shows how large they are.

That a value no longer changes with the window can have other reasons, and three of them are excluded:

- Around the observable the initial state may be at rest, for example in a polarized region, until something arrives from a distance. A second
  initial state is therefore followed as well, in which neighbouring qubits point in different directions, so that no symmetry keeps it at rest.
- With couplings over r sites, up to r shapes in a row can hold the same partners of a qubit. The shapes that are compared differ by r sites.
- When the evolution undoes itself, as in an echo, every window finds the initial value, unless it holds what disturbs the echo. Such
  evolutions are not treated in this way if they are recognized. In the others, for example an echo made with pulses, the qubits of a window
  lose their entanglement again. The estimated error is divided by the smallest fraction of the entanglement that was left at any time, because
  what the windows missed during the echo stays missing afterwards.
"""
import itertools
from dataclasses import dataclass, field

import numpy as np

from .compiler import keep_causal_cone, undoes_itself
from .derivatives import diagonal_terms_that_change
from .evolution import Evolution, split_by_support
from .operators import Operator, ProductState, generic_state
from .state_vector import StateVector, bytes_needed, conserved_ones, derivative

SMALLEST_GROWTH = 1.15           # every window shape has at least this many times the sites of the one before
FEWEST_SHAPES = 3                # one small change can be an accident, so the error is known only after two of them
SITES_FOR_THE_SECOND_STATE = 20  # In larger windows, the second initial state, which has no conserved quantity that would save work, is followed
UPDATES_FOR_THE_SECOND_STATE = 2e11        # only if this takes no more updates of amplitudes than this number,
WORTH_KNOWING = 10                         # and if the changes for the given state are not larger than this many times the target error.
TIMES_ON_THE_WAY = 8
SITES_FOR_THE_ENTANGLEMENT = 12  # windows of this size show whether the qubits lose their entanglement again
LEAST_ENTANGLEMENT = 0.01        # if a smaller fraction of it is left, the windows say nothing about the derivatives
ROUNDING = 1e-12                 # differences smaller than this, in units of the observable, are rounding errors


def placements(length, window_length):
    """The first sites of all intervals of the window length."""
    return range(max(1, length - window_length + 1))


def signed_intervals(length, window_length):
    """(start, length, sign): all intervals of the window length, minus the overlaps of neighbouring ones."""
    if length <= window_length:
        return [(0, length, 1)]
    return [(start, window_length, 1) for start in placements(length, window_length)] + [
        (start, window_length - 1, -1) for start in placements(length, window_length)[1:]]


def signed_windows(lattice, shape):
    """(start, shape, sign) of all windows and overlaps for one window shape."""
    for (row, rows, row_sign), (column, columns, column_sign) in itertools.product(signed_intervals(lattice.rows, shape[0]),
                                                                                    signed_intervals(lattice.columns, shape[1])):
        yield (row, column), (rows, columns), row_sign * column_sign


def is_applicable(expectation):
    """Linked clusters are for time evolutions on a lattice."""
    gates = expectation.evolution.gates
    return expectation.initial_state.lattice is not None and len(gates) > 0 and all(gate.generator is not None for gate in gates) and (
        not undoes_itself(gates))


def window_shapes(expectation, largest_window):
    """Growing window shapes (rows, columns), as square as the lattice allows, with at most `largest_window` sites. Every one can hold every
    term of the observable and every gate that matters: what fits into no window would be missing without a trace."""
    lattice = expectation.initial_state.lattice
    if lattice is None:
        raise ValueError("linked clusters need qubits on a lattice, for example Qubits(SquareLattice(6, 6))")
    if undoes_itself(expectation.evolution.gates):
        raise ValueError("linked clusters are not made for an echo: in a small window the evolution can cancel although it does not on the lattice")
    gates = keep_causal_cone(expectation.evolution.gates, expectation.observable)
    supports = {tuple(qubit for qubit, _ in string) for string in expectation.observable.terms if string} | {gate.qubits for gate in gates}
    needed = extent(lattice, supports)
    longest, shape, shapes = (lattice.rows, lattice.columns), [1, 1], []
    while True:
        growing = [direction for direction in (1, 0) if shape[direction] < longest[direction]]
        if not growing:
            return shapes
        # the shorter side grows; of two equal ones, the one along the longer side of the lattice
        shape[min(growing, key=lambda direction: (shape[direction], -longest[direction]))] += 1
        sites = shape[0] * shape[1]
        if sites > largest_window:
            return shapes
        if (sites >= 4 or tuple(shape) == longest) and all(have >= need for have, need in zip(shape, needed)) and (
                not shapes or sites >= SMALLEST_GROWTH * shapes[-1][0] * shapes[-1][1] or tuple(shape) == longest):
            shapes.append(tuple(shape))


def extent(lattice, supports):
    """The number of [rows, columns] that a window needs to hold every one of the supports."""
    needed = [1, 1]
    for support in supports:
        for direction, coordinates in enumerate(zip(*(lattice.position(site) for site in support))):
            needed[direction] = max(needed[direction], max(coordinates) - min(coordinates) + 1)
    return needed


class WindowProblems:
    """The windows of one expectation value. Windows that pose the same problem, such as those in the middle of a uniform lattice, are
    computed once."""

    def __init__(self, expectation, times):
        self.expectation, self.lattice, self.times = expectation, expectation.initial_state.lattice, times
        self.values = {}                     # shape -> {start: expectation value of the terms inside, for every time}
        self.different = {}                  # shape -> the different problems among its windows
        self.entanglement = {}               # shape -> smallest fraction of the entanglement that was left, for every time
        gates, self.strings_from, self.gates_from = expectation.evolution.gates, {}, {}
        for string in expectation.observable.terms:
            if string:
                self.strings_from.setdefault(string[0][0], []).append(string)
        for index, gate in enumerate(gates):
            self.gates_from.setdefault(min(gate.qubits), {}).setdefault(gate.qubits, []).append(index)
        self.gates_from = {site: {qubits: np.array(indices) for qubits, indices in found.items()} for site, found in self.gates_from.items()}
        numbers, contents = {}, {}
        for gate in gates:                   # two Hamiltonians can give the same matrix, but not the same derivative
            contents.setdefault(id(gate.matrix), (gate.matrix.tobytes(),) + (
                (gate.generator.hamiltonian.tobytes(), gate.generator.duration) if gate.generator else ()))
        self.matrix_number = np.array([numbers.setdefault((contents[id(gate.matrix)], gate.time), len(numbers)) for gate in gates])
        self.diagonal = np.array([np.count_nonzero(gate.matrix - np.diag(np.diag(gate.matrix))) == 0 for gate in gates], dtype=bool)
        self.acts_on_two = np.array([len(gate.qubits) == 2 for gate in gates], dtype=bool)
        states = expectation.initial_state.single_qubit_states
        self.state_bytes = [state.tobytes() for state in states]
        self.conserving = conserved_ones(expectation.initial_state, gates) >= 0
        self.bits = np.array([abs(state[1]) > 0.5 for state in states]).reshape(self.lattice.rows, self.lattice.columns)

    def sites(self, start, shape):
        return [self.lattice.site(start[0] + row, start[1] + column) for row in range(shape[0]) for column in range(shape[1])]

    def bytes_needed(self, shape):
        sites = shape[0] * shape[1]
        if not self.conserving:
            return bytes_needed(sites, -1)
        return max(bytes_needed(sites, int(self.bits[row:row + shape[0], column:column + shape[1]].sum()))
                   for row in placements(self.lattice.rows, shape[0]) for column in placements(self.lattice.columns, shape[1]))

    def strings_inside(self, number):
        """{string on the lattice: the same string on the sites of the window}"""
        return {string: tuple((number[site], letter) for site, letter in string)
                for first in number for string in self.strings_from.get(first, ()) if all(site in number for site, _ in string)}

    def gates_inside(self, sites, number, in_the_given_order=False):
        """Indices of the gates inside the window in the order in which they are applied, and a key that is the same for equal problems."""
        parts = [(indices, number[qubits[0]], number[qubits[-1]]) for first in sites for qubits, indices in self.gates_from.get(first, {}).items()
                 if all(qubit in number for qubit in qubits)]
        states = b"".join(self.state_bytes[site] for site in sites)
        if not parts:
            return np.zeros(0, dtype=np.int64), (states, b"")
        lengths = [len(indices) for indices, _, _ in parts]
        indices, first, last = (np.concatenate([part[0] for part in parts]), np.repeat([part[1] for part in parts], lengths),
                                np.repeat([part[2] for part in parts], lengths))
        order = np.argsort(indices)
        indices, first, last = indices[order], first[order], last[order]
        # Diagonal gates in a row commute. Sorted by their qubits, they look the same in windows that are shifted by one site.
        if not in_the_given_order:
            diagonal = self.diagonal[indices]
            run = 2 * np.cumsum(~diagonal) - ~diagonal
            order = np.lexsort((last, first, run))
            indices, first, last = indices[order], first[order], last[order]
        return indices, (states, np.stack([first, last, self.matrix_number[indices]]).tobytes())

    def problem(self, sites, number, indices, observable):
        gates = self.expectation.evolution.gates
        state = ProductState([self.expectation.initial_state.single_qubit_states[site] for site in sites])
        evolution = Evolution(sorted((gates[index].relabelled(number) for index in indices), key=lambda gate: gate.time),
                              self.expectation.evolution.duration)
        return type(self.expectation)(observable, state, evolution)

    def windows(self, shape):
        """The sites of all windows of the shape that hold a term of the observable."""
        for start in itertools.product(placements(self.lattice.rows, shape[0]), placements(self.lattice.columns, shape[1])):
            sites = self.sites(start, shape)
            if self.strings_inside(dict.fromkeys(sites, 0)):
                yield sites

    def different_problems(self, shape):
        """[(sites, their numbers, gates, terms, [(start, terms inside), ...]), ...] for the windows of the shape that hold a term."""
        if shape not in self.different:
            found = {}
            for start in itertools.product(placements(self.lattice.rows, shape[0]), placements(self.lattice.columns, shape[1])):
                sites = self.sites(start, shape)
                number = {site: index for index, site in enumerate(sites)}
                strings = self.strings_inside(number)
                if strings:
                    indices, key = self.gates_inside(sites, number)
                    members = found.setdefault(key, (sites, number, indices, {}, []))
                    members[3].update(dict.fromkeys(strings.values()))
                    members[4].append((start, strings))
            self.different[shape] = list(found.values())
        return self.different[shape]

    def updates_needed(self, shape):
        """The number of amplitudes times gates for the value from windows of one shape, if nothing is conserved."""
        parts = {window for _, window, _ in signed_windows(self.lattice, shape) if min(window) > 0 and window not in self.values}
        return sum(2.0 ** len(sites) * np.count_nonzero(self.acts_on_two[indices]) for window in parts
                   for sites, _, indices, _, _ in self.different_problems(window))

    def solve(self, shape):
        """Expectation values of the terms inside, for all windows of the shape."""
        if shape in self.values:
            return
        values = {}
        for sites, number, indices, wanted, members in self.different_problems(shape):
            strings = {string: column for column, string in enumerate(wanted)}
            problem = self.problem(sites, number, indices, Operator(dict.fromkeys(strings, 1.0)))
            table = StateVector(problem).expectation_values(list(strings), self.times)
            for start, inside in members:
                values[start] = sum(self.expectation.observable.terms[string].real * table[:, strings[local]] for string, local in inside.items())
        self.values[shape] = values

    def entanglement_left(self, shape):
        """How far the qubits in a window have come back to states of their own, for every time: the smallest fraction that was left, up to then, of
        the entanglement that a qubit had before. It is 1 if the entanglement only grows. The entanglement of a qubit with the others is measured by
        its linear entropy. The qubit and the window with the smallest fraction count, and all time steps, so that no echo is overlooked."""
        if shape not in self.entanglement:
            every = np.array(sorted({gate.time for gate in self.expectation.evolution.gates} | set(self.times)))
            left = np.ones(len(every))
            for sites, number, indices, _, _ in self.different_problems(shape):
                strings = [((qubit, letter),) for qubit in range(len(sites)) for letter in "XYZ"]
                problem = self.problem(sites, number, indices, Operator(dict.fromkeys(strings, 1.0)))
                polarizations = StateVector(problem).expectation_values(strings, every).reshape(len(every), len(sites), 3)
                entropies = 1 - (polarizations ** 2).sum(axis=2)
                left = np.minimum(left, ((entropies + ROUNDING) / (np.maximum.accumulate(entropies) + ROUNDING)).min(axis=1))
            self.entanglement[shape] = np.minimum.accumulate(left)[np.searchsorted(every, self.times)]
        return self.entanglement[shape]

    def value(self, shape):
        """The value on the lattice from windows of one shape, for every time, without the constant part of the observable."""
        total = np.zeros(len(self.times))
        for start, window, sign in signed_windows(self.lattice, shape):
            if min(window) > 0:
                self.solve(window)
                total = total + sign * self.values[window].get(start, 0.0)
        return total

    def derivative(self, shape, perturbation, memory_limit):
        """The derivative of the value at the last time from windows of one shape; nan if no window holds the observable and the operator."""
        found, perturbation_matrices = {}, {qubits: part.matrix(qubits) for qubits, part in split_by_support(perturbation).items()}
        changing = diagonal_terms_that_change(perturbation_matrices, self.expectation.evolution.gates)
        for start, window, sign in signed_windows(self.lattice, shape):
            sites = self.sites(start, window)
            number = {site: index for index, site in enumerate(sites)}
            strings = self.strings_inside(number)
            inside = {tuple(number[qubit] for qubit in qubits): matrix for qubits, matrix in perturbation_matrices.items()
                      if all(qubit in number for qubit in qubits)}
            if not strings or not inside:
                continue
            indices, key = self.gates_inside(sites, number, in_the_given_order=bool(changing))
            key += (tuple(sorted((qubits, matrix.tobytes()) for qubits, matrix in inside.items())),)
            observable = found.setdefault(key, (sites, number, indices, inside, {}))[4]
            for string, local in strings.items():
                observable[local] = observable.get(local, 0.0) + sign * self.expectation.observable.terms[string]
        total = np.zeros(1)
        for sites, number, indices, inside, observable in found.values():
            if max(map(abs, observable.values())) > ROUNDING * self.expectation.observable.size():
                local = Operator({tuple((number[site], letter) for site, letter in string): coefficient for string, coefficient
                                  in perturbation.terms.items() if string and all(site in number for site, _ in string)})
                problems = self.problem(sites, number, indices, Operator(observable)).orders_for_a_derivative(changing)
                total += np.mean([derivative(problem, local, inside, memory_limit) for problem in problems])
        return total if found else total + np.nan


class Comparison:
    """How uncertain a value is, judged from its changes with the window shape."""

    def __init__(self, expectation, shapes=()):
        lattice = expectation.initial_state.lattice
        self.whole = lattice and (lattice.rows, lattice.columns)
        self.reach = lattice and [max(1, sites - 1) for sites in extent(lattice, {gate.qubits for gate in expectation.evolution.gates})]
        self.shapes, self.most = list(shapes), 2 * expectation.observable.size()                 # no two expectation values differ by more
        self.rounding = ROUNDING * expectation.observable.size()

    def first_compared(self, last):
        """The shape from which on the values are compared with the one of the shape `last`. In between, the windows have grown by the reach of
        the couplings, in both directions of the lattice, or twice in one of them if the other one is used up. None if there is no such shape."""
        for first in range(last - FEWEST_SHAPES + 1, -1, -1):
            growth = [(new - old) / reach for new, old, reach in zip(self.shapes[last], self.shapes[first], self.reach)]
            if sum(growth) >= 2 and all(grown >= 1 or new == most for grown, new, most in zip(growth, self.shapes[last], self.whole)):
                return first
        return None

    def change(self, history, last=-1):
        """The largest change between neighbouring shapes before the shape `last`, for every time. It is infinite if there are too few shapes."""
        last = range(len(history))[last]
        first = self.first_compared(last)
        if first is None:
            return np.full(np.shape(history[last]), np.inf)
        return np.nan_to_num(np.abs(np.diff(history[first:last + 1], axis=0)).max(axis=0), nan=np.inf)

    def change_of_both(self, given, second, own_fall=None):
        """The larger one of the changes for the two initial states. If the second state was not followed in the largest windows, its change is
        assumed to have fallen there like the one of the given state, but no faster than it fell itself in as many shapes before, or than
        `own_fall` if this is known from another quantity."""
        change, change_of_second, missing = self.change(given), self.change(second), len(given) - len(second)
        given_before, second_before = self.change(given, len(second) - 1), self.change(second, max(-1 - missing, -len(second)))
        if missing and all(np.isfinite(changes).all() for changes in (change, change_of_second, given_before, second_before)):
            change_until, second_until, given_before, second_before = (
                np.maximum.accumulate(changes) for changes in (change, change_of_second, given_before, second_before))
            small = 0.01 * second_until + self.rounding                # a state at rest does not say how fast the change falls
            if own_fall is None:
                own_fall = second_until / np.maximum(second_before, self.rounding)
            change_of_second = change_of_second * np.minimum(1, np.maximum((change_until + small) / (given_before + small), own_fall))
        return np.maximum(change, change_of_second)

    def errors(self, given, second, entanglement_left, own_fall=None):
        """The errors of the last values in the history `given` for every time. `second` is the history for the second initial state. What did not
        fit into the windows does not come back later, so the largest change up to then counts."""
        largest = np.maximum.accumulate(self.change_of_both(given, second, own_fall))
        known = np.isfinite(largest)
        largest[known] = np.minimum(largest / np.maximum(entanglement_left, ROUNDING), np.maximum(largest, self.most))[known]
        return largest


@dataclass
class WindowSeries:
    """Values for every time, from the largest windows, with the history of the smaller ones."""
    values: np.ndarray
    window_errors: np.ndarray
    entanglement_left: np.ndarray                  # a fraction, for every time; see WindowProblems.entanglement_left()
    histories: tuple = field(repr=False)           # values for every shape, for the initial state and for the second one
    comparison: Comparison = field(repr=False)
    problems: tuple = field(repr=False)            # for the initial state, and for the second one

    @property
    def shapes(self):
        return self.comparison.shapes

    def derivative(self, perturbation, memory_limit):
        """The derivative of the value at the last time, and its error. The parts of the perturbation that share no window with the observable
        are missing in the value. The second problem shows whether they matter, because there the perturbation acts everywhere."""
        given, second = self.problems
        if self.shapes[-1] == self.comparison.whole:
            return float(given.derivative(self.shapes[-1], perturbation, memory_limit)[-1]), 0.0
        everywhere, values = spread_out(perturbation, given.expectation.evolution.gates), self.histories[1]
        followed = sum(rows * columns <= SITES_FOR_THE_SECOND_STATE for rows, columns in self.shapes[:len(values)])
        if self.comparison.first_compared(followed - 1) is None:
            followed = len(values)
        own_fall = None
        if len(self.shapes) == len(values) > followed:             # how fast the value settled in the windows that are not used here
            own_fall = self.comparison.change(values)[-1] / max(self.comparison.change(values, followed - 1)[-1], self.comparison.rounding)
        histories = [[problem.derivative(shape, operator, memory_limit) for shape in shapes]
                     for problem, operator, shapes in ((given, perturbation, self.shapes), (second, everywhere, self.shapes[:followed]))]
        value, left = float(np.nan_to_num(histories[0][-1][-1])), self.entanglement_left[-1:]
        return value, float(self.comparison.errors(*histories, left, own_fall)[-1]) if left > LEAST_ENTANGLEMENT else np.inf


def spread_out(perturbation, gates):
    """The strongest part of the perturbation on one qubit, and the one on two qubits, on every qubit or pair that has a Hamiltonian term."""
    strongest, terms = {}, {}
    for qubits, part in split_by_support(perturbation).items():
        strength = np.linalg.norm(part.matrix(qubits))
        if strength > strongest.get(len(qubits), (0,))[0]:
            strongest[len(qubits)] = strength, qubits, part
    for qubits in {tuple(sorted(gate.qubits)) for gate in gates if len(gate.qubits) in strongest}:
        _, original, part = strongest[len(qubits)]
        place = dict(zip(sorted(original), qubits))
        terms.update({tuple((place[qubit], letter) for qubit, letter in string): coefficient for string, coefficient in part.terms.items()})
    return Operator(terms)


def both_problems(expectation, times):
    """The windows for the initial state, and for a second one that is not at rest anywhere."""
    second = type(expectation)(expectation.observable, generic_state(expectation.initial_state, expectation.evolution.gates), expectation.evolution)
    return WindowProblems(expectation, times), WindowProblems(second, times)


def times_on_the_way(evolution):
    """The final time, and some ends of time steps before it."""
    ends = sorted({gate.time for gate in evolution.gates} | {evolution.duration})
    return np.array([ends[index] for index in sorted({round(position) for position in np.linspace(0, len(ends) - 1, TIMES_ON_THE_WAY + 1)})])


def compute(expectation, times, shapes, target_error, memory_limit, problems=None, only_the_end=False):
    """Let the windows grow until the values settle, the shapes are used up, or the memory is. `problems` are those of an earlier call for the
    same expectation value and times; their windows are not computed again. `only_the_end` says that the values on the way are not wanted."""
    given, second = problems or both_problems(expectation, times)
    comparison, histories, errors, left = Comparison(expectation), ([], []), np.zeros(len(times)), np.ones(len(times))
    wanted = slice(-1 if only_the_end else 0, None)
    for shape in shapes:
        whole = shape == comparison.whole                  # then nothing is missing, and there is nothing to compare
        needed = not histories[1] or comparison.first_compared(len(histories[1]) - 1) is None
        follow_second = not whole and (shape[0] * shape[1] <= SITES_FOR_THE_SECOND_STATE or needed)
        if given.bytes_needed(shape) > memory_limit or (follow_second and second.bytes_needed(shape) > memory_limit):
            break
        comparison.shapes.append(shape)
        histories[0].append(given.value(shape))
        if whole:
            errors, left = np.zeros(len(times)), np.ones(len(times))
            break
        if follow_second:
            histories[1].append(second.value(shape))
        if comparison.first_compared(len(comparison.shapes) - 1) is None:
            errors = np.full(len(times), np.inf)
            continue
        small = [shape for shape in comparison.shapes if shape[0] * shape[1] <= SITES_FOR_THE_ENTANGLEMENT]
        left = second.entanglement_left((small or comparison.shapes)[-1 if small else 0])
        errors = comparison.errors(*histories, left)
        missing = comparison.shapes[len(histories[1]):]
        settled = comparison.errors(histories[0], histories[0], left) <= WORTH_KNOWING * target_error
        if missing and (settled & (errors > target_error))[wanted].any() and second.bytes_needed(shape) <= memory_limit and (
                sum(map(second.updates_needed, missing)) <= UPDATES_FOR_THE_SECOND_STATE):
            histories[1].extend(map(second.value, missing))
            errors = comparison.errors(*histories, left)
        if errors[wanted].max() <= target_error:
            break
    return WindowSeries(histories[0][-1], errors, left, histories, comparison, (given, second)) if comparison.shapes else None
