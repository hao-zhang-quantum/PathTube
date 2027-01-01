"""The calculations on windows: the values of the strings of the observable, and what derivatives need."""
from concurrent.futures import ThreadPoolExecutor
from math import comb
from threading import Lock

import numpy as np

from .canonical import canonical_labels
from .derivatives import commuting_terms_that_change
from .evolution import Evolution, split_by_support
from .gate_table import GateTable, is_symmetric, layer_numbers, matrix_numbers
from .operators import Operator, ProductState
from .second_state import LONG_PRODUCT, hidden_changes
from .sparse_state import number_of_threads
from .state_vector import (BYTES_PER_TRANSITION, Known, StateVector, bytes_needed, conserved_ones, derivative_from, needs_all_amplitudes,
                           values_in_windows)
from .windows import number_of_sites, region_of, sites_of

SMALL_WINDOW = 2 ** 14           # amplitudes; the kernel solves many of these windows in one call,
SHARE_FOR_GATES = 0.25           # as long as their gates do not take more than this part of memory_limit
BYTES_PER_GATE = 60              # in such a call
SHARE_FOR_TRANSITIONS = 0.25     # part of the memory for what derivatives have in common
ROUNDING = 1e-12                 # differences smaller than this, in units of the observable, are rounding errors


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
        self.gates_on = {qubits: np.array(indices) for qubits, indices in self.gates_on.items()}
        self.table = GateTable(expectation.evolution)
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
            for index, labels in self.labels_of_the_edge(number).items():
                sites[index] += labels
            seen = tuple(sites), tuple(couplings)                   # a translated copy looks the same at once
            if seen not in self.known_labels:
                self.known_labels[seen] = canonical_labels(sites, couplings)
            labels, key = self.known_labels[seen]
            self.posed[region] = dict(sorted(zip(number, labels), key=lambda item: item[1])), key
        return self.posed[region]

    def labels_of_the_edge(self, number):
        """{number of a site: what else happens there, as numbers}; see embedded_windows.py"""
        return {}

    def window_table(self, number):
        """The gates of a window for the kernel."""
        return self.table.window(self.gates_of(number), number)

    def problem(self, number, observable):
        """The expectation value of an observable on the sites of a window, with the gates inside."""
        gates, states = self.expectation.evolution.gates, self.expectation.initial_state.single_qubit_states
        evolution = Evolution([gates[index].relabelled(number) for index in self.gates_of(number)], self.expectation.evolution.duration)
        return type(self.expectation)(observable, ProductState([states[site] for site in number]), evolution)

    def gates_of(self, number):
        """The indices of the gates inside a window, in order."""
        inside = [self.gates_on[qubits] for site in number for qubits, _ in self.kinds_from.get(site, ())
                  if qubits[0] in number and qubits[-1] in number]
        return np.sort(np.concatenate(inside)) if inside else np.zeros(0, dtype=np.int64)

    def expectation_values(self, problems, times):
        """[values of the strings (columns) for every time (rows)] for a list of problems (numbers of the sites, strings)."""
        def solve(indices, threads):
            """In one call, or in several, so that the gates of the windows do not take much memory."""
            values, windows, needed = [], [], 0
            for number, strings in (problems[index] for index in indices):
                windows.append(([states[site] for site in number], self.window_table(number), list(strings)))
                needed += BYTES_PER_GATE * len(windows[-1][1].times)
                if needed > SHARE_FOR_GATES * self.memory_limit:
                    values += values_in_windows(windows, self.table, times, threads)
                    windows, needed = [], 0
            return values + (values_in_windows(windows, self.table, times, threads) if windows else [])

        problems, states = list(problems), self.expectation.initial_state.single_qubit_states
        regions = [region_of(number) for number, _ in problems]
        amplitudes = [self.amplitudes(region) for region in regions]
        order = sorted(range(len(problems)), key=amplitudes.__getitem__, reverse=True)
        small = [index for index in order if amplitudes[index] <= SMALL_WINDOW]
        large = order[:len(order) - len(small)]
        found = dict(zip(small, solve(small, number_of_threads())))
        found.update(zip(large, side_by_side(lambda place, threads: solve([large[place]], threads)[0], [amplitudes[index] for index in large],
                                             [self.bytes_for(regions[index]) for index in large], self.memory_limit)))
        return [found[index] for index in range(len(problems))]

    def parts(self, size):
        """(region, weight, strings) for all windows and overlaps of a family. The strings are the terms of the observable that it stands for."""
        for support, strings in self.strings.items():
            for region, weight in self.families.weights(support, size).items():
                yield region, weight, strings

    def bytes_for(self, region):
        return bytes_needed(number_of_sites(region), number_of_sites(region & self.ones) if self.conserving else -1)

    def bytes_needed(self, size):
        return max(map(self.bytes_for, self.families.windows(size)))

    def bytes_for_a_derivative(self, size, perturbation):
        keep_all = not self.conserving or needs_all_amplitudes(self.expectation.observable, perturbation)
        return max(bytes_needed(number_of_sites(region), -1 if keep_all else number_of_sites(region & self.ones), states=2)
                   for region in self.families.windows(size))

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
        changing, observables = commuting_terms_that_change(matrices, self.expectation.evolution.gates), {}
        for region, weight, strings in self.parts(size):
            number = self.pose(region)[0]
            if region in observables or any(all(qubit in number for qubit in qubits) for qubits in matrices):
                observable = observables.setdefault(region, {})
                for string in strings:
                    local = tuple((number[site], letter) for site, letter in string)
                    observable[local] = observable.get(local, 0.0) + weight * self.expectation.observable.terms[string].real
        # Copies of a window in which the perturbation is the same as well need only one calculation, for all their observables together.
        together = {}
        for region, observable in observables.items():
            number, key = self.pose(region)
            inside = part_inside(matrices, number)
            same = region if changing else (key, frozenset((qubits, matrix.tobytes()) for qubits, matrix in inside.items()))
            total = together.setdefault(same, (region, inside, {}))[2]
            for string, coefficient in observable.items():
                total[string] = total.get(string, 0.0) + coefficient
        parts, wanted, smallest = {}, [], ROUNDING * self.expectation.observable.size()
        for region, inside, observable in together.values():
            scale = max(observable.values(), key=abs)
            if abs(scale) > smallest:
                number, key = self.pose(region)
                observable = tuple(sorted((string, coefficient / scale) for string, coefficient in observable.items()))
                keep_all = needs_all_amplitudes(Operator(dict(observable)), perturbation)
                # The order of the gates that commute without the perturbation can matter with it, and it is not part of the key.
                key = region if changing else key, observable, keep_all
                if key not in parts:
                    wanted.append((key, number, -1 if keep_all or not self.conserving else number_of_sites(region & self.ones)))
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


def part_inside(matrices, number):
    """{numbers of the qubits, in order: matrix} for the parts of a perturbation {qubits: matrix} that act inside a window."""
    inside = {tuple(number[qubit] for qubit in qubits): matrix for qubits, matrix in matrices.items() if all(qubit in number for qubit in qubits)}
    exchanged = np.ix_([0, 2, 1, 3], [0, 2, 1, 3])
    return {tuple(sorted(qubits)): matrix[exchanged] if qubits[0] > qubits[-1] else matrix for qubits, matrix in inside.items()}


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
