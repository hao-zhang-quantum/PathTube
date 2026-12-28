"""Linked clusters: the expectation value in a large system from exact calculations on small windows of it.

Correlations spread at a finite speed, so for a while a local observable does not notice how large the system is. Its value is put together from
small windows around it, which grow along the couplings of the Hamiltonian, minus their overlaps (windows.py). This is exact up to the
correlations that do not fit into a window, and the change with the size of the windows shows how large they are.

That a value no longer changes with the windows can have other reasons, and four of them are taken care of:

- Around the observable the initial state may be at rest, for example in a polarized region, until something arrives from a distance. A second
  initial state is therefore followed as well, in which neighbouring qubits point in different directions, so that no symmetry keeps it at rest.
- Larger windows can hold the same surroundings of the observable, for example if they have grown at the edges of the lattice only. The families
  that are compared differ in the distance up to which every qubit shares a window with the observable.
- When the evolution undoes itself, as in an echo, every window finds the initial value, unless it holds what disturbs the echo. Such
  evolutions are not treated in this way if they are recognized. In the others, for example an echo made with pulses, the qubits of a window
  lose their entanglement again. The estimated error is divided by the smallest fraction of the entanglement that was left at any time, because
  what the windows missed during the echo stays missing afterwards.
- Couplings that fall off slowly with the distance are taken in little by little, so that every family of windows adds only a small part of their
  influence. The change is therefore multiplied by the ratio of what is still left out to what was added (left_out.py).
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from math import comb
from threading import Lock

import numpy as np

from .canonical import canonical_labels
from .compiler import undoes_itself
from .derivatives import diagonal_terms_that_change
from .evolution import Evolution, split_by_support
from .left_out import LeftOut, strengths_of
from .operators import Operator, ProductState
from .second_state import LONG_PRODUCT, generic_state, hidden_changes
from .sparse_state import number_of_threads
from .state_vector import BYTES_PER_TRANSITION, Known, StateVector, bytes_needed, conserved_ones, derivative_from, needs_all_amplitudes
from .windows import TOLERANCE, Graph, WindowFamilies, number_of_sites, region_of, sites_of

FEWEST_FAMILIES = 3              # one small change can be an accident, so the error is known only after two of them,
MORE_SITES = 5                   # and after the windows have grown by so many sites, because a single site more changes little by itself.
MORE_SITES_ON_A_CHAIN = 2        # There, every further site leads further away from the observable, unless this is a long product.
SITES_FOR_THE_SECOND_STATE = 16  # In larger windows, the second initial state, which has no conserved quantity that would save work, is followed
UPDATES_FOR_THE_SECOND_STATE = 1e10        # only if the given state alone would reach the target error, and if this takes no more updates of
                                           # amplitudes than this number, than there were for the given state, or than the next larger windows.
TIMES_ON_THE_WAY = 8
SITES_FOR_THE_ENTANGLEMENT = 12  # windows of this size show whether the qubits lose their entanglement again
LEAST_ENTANGLEMENT = 0.01        # if a smaller fraction of it is left, the windows say nothing about the derivatives
SHARE_FOR_TRANSITIONS = 0.25     # part of the memory for what derivatives have in common
ROUNDING = 1e-12                 # differences smaller than this, in units of the observable, are rounding errors


def is_applicable(expectation):
    """Linked clusters are for time evolutions."""
    gates = expectation.evolution.gates
    return len(gates) > 0 and all(gate.generator is not None for gate in gates) and not undoes_itself(gates)


def window_families(expectation, largest_window):
    """The growing families of windows around the observable, with at most `largest_window` sites."""
    if undoes_itself(expectation.evolution.gates):
        raise ValueError("linked clusters are not made for an echo: in a small window the evolution can cancel although it does not as a whole")
    graph = Graph(strengths_of_the_couplings(expectation.evolution))
    return WindowFamilies(graph, [region_of(qubit for qubit, _ in string) for string in expectation.observable.terms if string], largest_window)


def strengths_of_the_couplings(evolution):
    """{(first qubit, second qubit): the size of their part of the Hamiltonian, averaged over the evolution}"""
    norms, strengths = {}, {}
    for gate in evolution.gates:
        if len(gate.qubits) == 2:
            generator, pair = gate.generator, tuple(sorted(gate.qubits))
            if id(generator) not in norms:
                norms[id(generator)] = abs(generator.duration) * np.linalg.norm(generator.hamiltonian, 2) if generator else 1.0
            strengths[pair] = strengths.get(pair, 0.0) + norms[id(generator)]
    return strengths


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


class WindowProblems:
    """The windows of one expectation value. Windows that pose the same problem, such as those in the middle of a uniform lattice, are
    computed once."""

    def __init__(self, expectation, times, families, memory_limit):
        self.expectation, self.times, self.families, self.memory_limit = expectation, times, families, memory_limit
        self.solved = {}                     # problem -> {string on the sites of the window: its expectation value for every time}
        self.posed, self.entanglement, self.values, self.known_matrices = {}, {}, {}, Known(memory_limit)
        self.transitions, self.known_changes = {}, Known(memory_limit)         # for derivatives
        self.room, self.lock = SHARE_FOR_TRANSITIONS * memory_limit, Lock()    # what the transitions may still take
        self.products = {}                   # for every family: the values of the long products
        self.strings = {}                    # support of a term -> all strings with this support
        for string in expectation.observable.terms:
            if string:
                self.strings.setdefault(region_of(qubit for qubit, _ in string), []).append(string)
        gates, states = expectation.evolution.gates, expectation.initial_state.single_qubit_states
        self.gates_on = {}
        for index, gate in enumerate(gates):
            self.gates_on.setdefault(gate.qubits, []).append(index)
        self.kinds, self.kinds_from = {}, {}       # what the gates on the same qubits are, as a number, and for every qubit where to find them
        self.symmetric, self.known_labels = {}, {}          # whether the two qubits can be exchanged, for every kind; the labels of known windows
        described = np.array([layer_numbers(gates), matrix_numbers(gates)], dtype=np.int64).reshape(2, -1)
        for qubits, indices in self.gates_on.items():
            kind = self.kinds.setdefault(described[:, indices].tobytes(), len(self.kinds))
            self.kinds_from.setdefault(min(qubits), []).append((qubits, kind))
            if kind not in self.symmetric:
                self.symmetric[kind] = all(is_symmetric(gates[index]) for index in {id(gates[index].matrix): index for index in indices}.values())
        self.state_bytes = [state.tobytes() for state in states]
        self.conserving = conserved_ones(expectation.initial_state, gates) >= 0
        self.ones = region_of(site for site, state in enumerate(states) if abs(state[1]) > 0.5)

    def pose(self, region):
        """The sites of a region with their numbers in it, in the order of the numbers, and a key that is the same for equal problems."""
        if region not in self.posed:
            number = {site: index for index, site in enumerate(sites_of(region))}
            inside = [(number[qubits[0]], number[qubits[-1]], kind) for site in number for qubits, kind in self.kinds_from.get(site, ())
                      if qubits[0] in number and qubits[-1] in number]
            sites, couplings = [(self.state_bytes[site],) for site in number], []
            for first, second, kind in sorted(inside):
                if first == second:
                    sites[first] += (kind,)
                else:
                    couplings.append((first, second, kind, self.symmetric[kind]))
            seen = tuple(sites), tuple(couplings)                   # a translated copy looks the same at once
            if seen not in self.known_labels:
                self.known_labels[seen] = canonical_labels(sites, couplings)
            labels, key = self.known_labels[seen]
            self.posed[region] = dict(sorted(zip(number, labels), key=lambda item: item[1])), key
        return self.posed[region]

    def problem(self, number, observable):
        """The expectation value of an observable on the sites of a window, with the gates inside."""
        gates, states = self.expectation.evolution.gates, self.expectation.initial_state.single_qubit_states
        indices = sorted(index for site in number for qubits, _ in self.kinds_from.get(site, ()) if all(qubit in number for qubit in qubits)
                         for index in self.gates_on[qubits])
        evolution = Evolution([gates[index].relabelled(number) for index in indices], self.expectation.evolution.duration)
        return type(self.expectation)(observable, ProductState([states[site] for site in number]), evolution)

    def expectation_values(self, problems, times):
        """[values of the strings (columns) for every time (rows)] for a list of problems (numbers of the sites, strings)."""
        def solve(index, threads):
            number, strings = problems[index]
            problem = self.problem(number, Operator(dict.fromkeys(strings, 1.0)))
            return StateVector(problem, threads=threads, known_matrices=self.known_matrices).expectation_values(list(strings), times)

        problems = list(problems)
        regions = [region_of(number) for number, _ in problems]
        return side_by_side(solve, [self.amplitudes(region) for region in regions], [self.bytes_for(region) for region in regions], self.memory_limit)

    def parts(self, size):
        """(region, weight, strings) for all windows and overlaps of a family. The strings are the terms of the observable that it stands for."""
        for support, strings in self.strings.items():
            for region, weight in self.families.weights(support, size).items():
                yield region, weight, strings

    def bytes_for(self, region):
        return bytes_needed(number_of_sites(region), number_of_sites(region & self.ones) if self.conserving else -1)

    def bytes_needed(self, size):
        return max(map(self.bytes_for, self.families.windows(size)))

    def updates_needed(self, size):
        """The number of amplitudes times two-qubit gates for the value from a family of windows, without what has been solved already."""
        different = {self.pose(region)[1]: region for region, _, _ in self.parts(size)}
        updates = 0.0
        for region in (region for key, region in different.items() if key not in self.solved):
            updates += self.amplitudes(region) * self.gates_inside(self.pose(region)[0])
        return updates

    def gates_inside(self, number):
        """The number of two-qubit gates between the sites of a window."""
        return sum(len(self.gates_on[qubits]) for site in number for qubits, _ in self.kinds_from.get(site, ())
                   if len(qubits) == 2 and all(qubit in number for qubit in qubits))

    def amplitudes(self, region):
        """The number of amplitudes that can differ from zero."""
        return comb(number_of_sites(region), number_of_sites(region & self.ones)) if self.conserving else 2 ** number_of_sites(region)

    def value(self, size):
        """The value from a family of windows, for every time, without the constant part of the observable."""
        if size not in self.values:
            self.values[size] = self.find_value(size)
        return self.values[size]

    def find_value(self, size):
        wanted, parts = {}, []
        for region, weight, strings in self.parts(size):
            number, key = self.pose(region)
            for string in strings:
                local = tuple((number[site], letter) for site, letter in string)
                parts.append((key, local, weight * self.expectation.observable.terms[string].real))
                if local not in self.solved.get(key, ()):
                    wanted.setdefault(key, (number, {}))[1][local] = None
        for (key, (_, strings)), values in zip(wanted.items(), self.expectation_values(wanted.values(), self.times)):
            self.solved.setdefault(key, {}).update(zip(strings, values.T))
        return sum((coefficient * self.solved[key][local] for key, local, coefficient in parts), np.zeros(len(self.times)))

    def hidden_changes(self, sizes):
        """What the changes of the values from one of these families to the next hide, because long products have decayed (see second_state)."""
        coefficients = {string: coefficient.real for string, coefficient in self.expectation.observable.terms.items() if len(string) >= LONG_PRODUCT}
        if not coefficients:
            return None
        for size in (size for size in sizes if size not in self.products):
            products = {string: np.zeros(len(self.times)) for string in coefficients}
            for region, weight, strings in self.parts(size):
                for string in products.keys() & strings:
                    number, key = self.pose(region)
                    products[string] += weight * self.solved[key][tuple((number[site], letter) for site, letter in string)]
            self.products[size] = list(products.values())
        return hidden_changes(np.array([self.products[size] for size in sizes]), list(coefficients.values()))

    def entanglement_left(self, size):
        """How far the qubits in a window have come back to states of their own, for every time: the smallest fraction that was left, up to then, of
        the entanglement that a qubit had before. It is 1 if the entanglement only grows. The entanglement of a qubit with the others is measured by
        its linear entropy. The qubit and the window with the smallest fraction count, and all time steps, so that no echo is overlooked."""
        if size not in self.entanglement:
            every = np.array(sorted({gate.time for gate in self.expectation.evolution.gates} | set(self.times)))
            left, different = np.ones(len(every)), {}
            for window in self.families.windows(size):
                number, key = self.pose(window)
                different.setdefault(key, number)
            problems = [(number, [((qubit, letter),) for qubit in range(len(number)) for letter in "XYZ"]) for number in different.values()]
            for (number, _), polarizations in zip(problems, self.expectation_values(problems, every)):
                entropies = 1 - (polarizations.reshape(len(every), len(number), 3) ** 2).sum(axis=2)
                left = np.minimum(left, ((entropies + ROUNDING) / (np.maximum.accumulate(entropies) + ROUNDING)).min(axis=1))
            self.entanglement[size] = np.minimum.accumulate(left)[np.searchsorted(every, self.times)]
        return self.entanglement[size]

    def derivative(self, size, perturbation, memory_limit):
        """The derivative of the value at the last time from a family of windows; nan if no window holds the observable and the operator. What
        has to be computed for it in a window serves all derivatives, and is kept."""
        matrices = {qubits: part.matrix(qubits) for qubits, part in split_by_support(perturbation).items()}
        changing, observables = diagonal_terms_that_change(matrices, self.expectation.evolution.gates), {}
        for region, weight, strings in self.parts(size):
            number = self.pose(region)[0]
            if region in observables or any(all(qubit in number for qubit in qubits) for qubits in matrices):
                observable = observables.setdefault(region, {})
                for string in strings:
                    local = tuple((number[site], letter) for site, letter in string)
                    observable[local] = observable.get(local, 0.0) + weight * self.expectation.observable.terms[string].real
        parts, wanted, smallest = {}, [], ROUNDING * self.expectation.observable.size()
        for region, observable in observables.items():
            scale = max(observable.values(), key=abs)
            if abs(scale) > smallest:
                number, key = self.pose(region)
                observable = tuple(sorted((string, coefficient / scale) for string, coefficient in observable.items()))
                keep_all = needs_all_amplitudes(Operator(dict(observable)), perturbation)
                # The order of diagonal gates matters if the perturbation is not diagonal, and it is not part of the key.
                key = region if changing else key, observable, keep_all
                if key not in parts:
                    wanted.append((key, number, -1 if keep_all or not self.conserving else number_of_sites(region & self.ones)))
                inside = {tuple(number[qubit] for qubit in qubits): matrix for qubits, matrix in matrices.items()
                          if all(qubit in number for qubit in qubits)}
                parts.setdefault(key, []).append((scale, inside))

        def solve(index, threads):
            key, number, _ = wanted[index]
            found = self.transitions.get(key)
            if found is None:
                problems = self.problem(number, Operator(dict(key[1]))).orders_for_a_derivative(changing)
                found = [StateVector(problem, key[2], memory_limit=memory_limit, threads=threads, known_matrices=self.known_matrices)
                         .transitions(problem.observable) for problem in problems]
                with self.lock:
                    needed = BYTES_PER_TRANSITION * sum(map(len, found))
                    if needed <= self.room:
                        self.room -= needed
                        self.transitions[key] = found
            return sum(scale * np.mean([derivative_from(transitions, inside, self.known_changes) for transitions in found])
                       for scale, inside in parts[key])

        known = [key in self.transitions for key, _, _ in wanted]
        amplitudes = [1 if there else 2 ** len(number) if ones < 0 else comb(len(number), ones) for there, (_, number, ones) in zip(known, wanted)]
        memory = [1 if there else bytes_needed(len(number), ones, states=2) + BYTES_PER_TRANSITION * self.gates_inside(number)
                  for there, (_, number, ones) in zip(known, wanted)]
        return np.full(1, sum(side_by_side(solve, amplitudes, memory, memory_limit)) if observables else np.nan)


def side_by_side(solve, amplitudes, memory, memory_limit):
    """[solve(index, number of threads)] for problems with these numbers of amplitudes and bytes. As many problems are solved side by side as fit
    into the memory. The threads work together only when there are fewer problems than threads."""
    left, found, threads = sorted(range(len(amplitudes)), key=lambda index: amplitudes[index]), {}, number_of_threads()
    while left:
        most = amplitudes[left[-1]]
        fitting = memory_limit // max(memory[index] for index in left)
        workers = int(max(1, min(threads, fitting, np.ceil(sum(amplitudes[index] for index in left) / most))))
        together = [index for index in reversed(left) if workers == threads or 4 * amplitudes[index] > most]
        with ThreadPoolExecutor(workers) as pool:
            found.update(zip(together, pool.map(lambda index: solve(index, threads // workers), together)))
        left = left[:len(left) - len(together)]
    return [found[index] for index in range(len(amplitudes))]


class Comparison:
    """How uncertain a value is, judged from its changes from one family of windows to the next."""

    def __init__(self, expectation, families, sizes=(), scale=1.0, perturbation=None):
        """`scale` is the size of what is compared, in units of the observable. `perturbation` belongs to a derivative (see LeftOut)."""
        self.families, self.sizes, self.scale = families, list(sizes), scale
        self.most, self.rounding = 2 * scale * expectation.observable.size(), ROUNDING * scale * expectation.observable.size()   # no change is larger
        self.has_long_products = any(len(string) >= LONG_PRODUCT for string in expectation.observable.terms)
        self.left_out = LeftOut(families, [(coefficient, region_of(qubit for qubit, _ in string))
                                           for string, coefficient in expectation.observable.terms.items() if string], scale, perturbation)

    def first_compared(self, last, more_sites=None):
        """The family from which on the values are compared with those of the family `last`. In between, the windows have grown by `more_sites`, and
        so has the distance up to which every qubit shares a window with the observable. None if there is no such family."""
        covered = [self.families.distance_covered(size) for size in self.sizes[:last + 1]]
        if more_sites is None:
            more_sites = MORE_SITES_ON_A_CHAIN if self.families.graph.is_chain and not self.has_long_products else MORE_SITES
        return next((first for first in range(last - FEWEST_FAMILIES + 1, -1, -1) if self.sizes[last] >= self.sizes[first] + more_sites and
                     (covered[last] >= covered[first] + 1 - TOLERANCE or np.isinf(covered[first]))), None)

    def change(self, history, last=-1, hidden=None):
        """The largest change from one family to the next, for every time, between the first one that is compared and the family `last`, or what the
        couplings that are still left out can add if this is more. Infinite if there are too few families. `hidden` is added to the changes."""
        last = range(len(history))[last]
        first = self.first_compared(last)
        if first is None:
            return np.full(np.shape(history[last]), np.inf)
        changes = np.nan_to_num(np.abs(np.diff(history[first:last + 1], axis=0)) + (0.0 if hidden is None else hidden[first:last]), nan=np.inf)
        return np.maximum(changes.max(axis=0), np.minimum(self.left_out.can_add(changes, self.sizes[first:last + 1]), self.most))

    def change_of_both(self, given, second, own_fall=None, hidden=None):
        """The larger one of the changes for the two initial states. If the second state was not followed in the largest windows, its change is
        assumed to have fallen there like the one of the given state, but no faster than it fell itself in as many families before, or than
        `own_fall` if this is known from another quantity."""
        change, change_of_second, missing = self.change(given), self.change(second, hidden=hidden), len(given) - len(second)
        given_before, second_before = self.change(given, len(second) - 1), self.change(second, max(-1 - missing, -len(second)), hidden)
        if missing and all(np.isfinite(changes).all() for changes in (change, change_of_second, given_before, second_before)):
            change_until, second_until, given_before, second_before = (
                np.maximum.accumulate(changes) for changes in (change, change_of_second, given_before, second_before))
            small = 0.01 * second_until + self.rounding                # a state at rest does not say how fast the change falls
            if own_fall is None:
                own_fall = second_until / np.maximum(second_before, self.rounding)
            change_of_second = change_of_second * np.minimum(1, np.maximum((change_until + small) / (given_before + small), own_fall))
        return np.maximum(change, change_of_second)

    def errors(self, given, second, entanglement_left, own_fall=None, hidden=None):
        """The errors of the last values in the history `given` for every time. `second` is the history for the second initial state, and `hidden`
        what its changes do not show. What did not fit into the windows does not come back later, so the largest change up to then counts."""
        largest = np.maximum.accumulate(self.change_of_both(given, second, own_fall, hidden))
        known = np.isfinite(largest)
        largest[known] = np.minimum(largest / np.maximum(entanglement_left, ROUNDING), np.maximum(largest, self.most))[known]
        return largest


@dataclass
class WindowSeries:
    """Values for every time, from the largest windows, with the history of the smaller ones."""
    values: np.ndarray
    window_errors: np.ndarray
    entanglement_left: np.ndarray                  # a fraction, for every time; see WindowProblems.entanglement_left()
    histories: tuple = field(repr=False)           # values for every family, for the initial state and for the second one
    comparison: Comparison = field(repr=False)
    problems: tuple = field(repr=False)            # for the initial state, and for the second one

    @property
    def sizes(self):
        """The largest number of sites of the windows, for every family."""
        return self.comparison.sizes

    def derivative(self, perturbation, memory_limit):
        """The derivative of the value at the last time, and its error. The parts of the perturbation that share no window with the observable
        are missing in the value. The second problem shows whether they matter, because there the perturbation acts everywhere."""
        given, second = self.problems
        if given.families.is_whole(self.sizes[-1]):
            return float(given.derivative(self.sizes[-1], perturbation, memory_limit)[-1]), 0.0
        everywhere, values = spread_out(perturbation, given.expectation.evolution.gates), self.histories[1]
        duration = given.expectation.evolution.duration
        comparison = Comparison(given.expectation, given.families, self.sizes, duration * everywhere.size(),
                                strengths_of(split_by_support(perturbation), duration))
        followed = sum(size <= SITES_FOR_THE_SECOND_STATE for size in self.sizes[:len(values)])
        if self.comparison.first_compared(followed - 1) is None:
            followed = len(values)
        own_fall = None
        if len(self.sizes) == len(values) > followed:             # how fast the value settled in the windows that are not used here
            own_fall = self.comparison.change(values)[-1] / max(self.comparison.change(values, followed - 1)[-1], self.comparison.rounding)
        histories = [[problem.derivative(size, operator, memory_limit) for size in sizes]
                     for problem, operator, sizes in ((given, perturbation, self.sizes), (second, everywhere, self.sizes[:followed]))]
        value, left = float(np.nan_to_num(histories[0][-1][-1])), self.entanglement_left[-1:]
        return value, float(comparison.errors(*histories, left, own_fall)[-1]) if left > LEAST_ENTANGLEMENT else np.inf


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


def both_problems(expectation, times, families, memory_limit):
    """The windows for the initial state, and for a second one that is not at rest anywhere."""
    second = type(expectation)(expectation.observable, generic_state(expectation.initial_state, expectation.evolution.gates, expectation.observable),
                              expectation.evolution)
    return WindowProblems(expectation, times, families, memory_limit), WindowProblems(second, times, families, memory_limit)


def times_on_the_way(evolution):
    """The final time, and some ends of time steps before it."""
    ends = sorted({gate.time for gate in evolution.gates} | {evolution.duration})
    return np.array([ends[index] for index in sorted({round(position) for position in np.linspace(0, len(ends) - 1, TIMES_ON_THE_WAY + 1)})])


def compute(expectation, times, families, sizes, target_error, memory_limit, problems=None, only_the_end=False, allowed=lambda size, updates: True):
    """Let the windows grow until the values settle, the sizes are used up, the memory is, or a family is not `allowed`. `problems` are those of
    an earlier call for the same expectation value and times; their windows are not computed again. `only_the_end` says that the values on the
    way are not wanted."""
    given, second = problems or both_problems(expectation, times, families, memory_limit)
    comparison, histories, errors, left = Comparison(expectation, families), ([], []), np.zeros(len(times)), np.ones(len(times))
    wanted, updates = slice(-1 if only_the_end else 0, None), [0.0, 0.0]            # for the given state, and for the second one in large windows
    for size, larger in zip(sizes, [*sizes[1:], None]):
        whole = families.is_whole(size)                    # then nothing is missing, and there is nothing to compare
        too_short = not histories[1] or comparison.first_compared(len(histories[1]) - 1) is None
        follow_second = not whole and (size <= SITES_FOR_THE_SECOND_STATE or too_short)
        if not families.is_manageable(size):
            break
        needed = given.updates_needed(size)
        if given.bytes_needed(size) > memory_limit or (follow_second and second.bytes_needed(size) > memory_limit) or not allowed(size, needed):
            break
        comparison.sizes.append(size)
        updates[0] += needed
        histories[0].append(given.value(size))
        if whole:
            errors, left = np.zeros(len(times)), np.ones(len(times))
            break
        if follow_second:
            histories[1].append(second.value(size))
        if comparison.first_compared(len(comparison.sizes) - 1) is None:
            errors = np.full(len(times), np.inf)
            continue
        small = [size for size in comparison.sizes if size <= SITES_FOR_THE_ENTANGLEMENT]
        left = second.entanglement_left((small or comparison.sizes)[-1 if small else 0])
        errors = comparison.errors(*histories, left, hidden=second.hidden_changes(comparison.sizes[:len(histories[1])]))
        settled = comparison.errors(histories[0], histories[0], left) <= target_error
        if len(histories[1]) < len(histories[0]) and (settled & (errors > target_error))[wanted].any():
            most = max(updates[0], UPDATES_FOR_THE_SECOND_STATE, given.updates_needed(larger) if larger and families.is_manageable(larger) else 0)
        for missing in comparison.sizes[len(histories[1]):]:
            needed = second.updates_needed(missing)
            if not (settled & (errors > target_error))[wanted].any() or second.bytes_needed(missing) > memory_limit or updates[1] + needed > most:
                break
            updates[1] += needed
            histories[1].append(second.value(missing))
            errors = comparison.errors(*histories, left, hidden=second.hidden_changes(comparison.sizes[:len(histories[1])]))
        if errors[wanted].max() <= target_error:
            break
    return WindowSeries(histories[0][-1], errors, left, histories, comparison, (given, second)) if comparison.sizes else None
