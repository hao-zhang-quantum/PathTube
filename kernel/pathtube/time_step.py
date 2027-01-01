"""The error of splitting a time evolution into time steps.

The calculation is repeated with half the time step. For a splitting formula of order p the error falls by 2^p, so the change shows how large
it is. This holds only for short steps, so a step that is too coarse is compared with one that is short enough. Complete state vectors and
windows of a lattice are compared with themselves. For everything else the error is measured on small clusters of qubits around the observable,
because it is local, like the Hamiltonian.
"""
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .compiler import undoes_itself
from .evolution import Evolution
from .operators import Operator, ProductState
from .second_state import generic_state
from .state_vector import StateVector, TooLarge

LONGEST_AUTOMATIC_FACTOR = 4         # the automatic time step is at most half of this times the default of time_evolution()
MOST_HALVINGS = 7
COARSEST = 1.25                      # the power law holds for shorter time steps than this, in units of the couplings (Splitting.coarseness)
ROUNDING = 1e-12                     # a derivative that is smaller vanishes
SAFETY = 1.5                         # the error does not follow the power law exactly
LATE = 0.7                           # a single value is compared from this fraction of the duration on
QUBITS_OF_A_CLUSTER = 14
LARGEST_CLUSTER = 20


def times_to_compare(evolution):
    """The final time, and the ends of the time steps shortly before it: at a single time the change can vanish by accident. After an operator
    has been inserted, as in an echo, the values on the way say little about the final one."""
    if any(gate.instantaneous for gate in evolution.gates):
        return np.array([evolution.duration])
    return np.array(sorted({gate.time for gate in evolution.gates if gate.time >= LATE * evolution.duration} | {evolution.duration}))


@dataclass
class Refined:
    """An evolution with a suitable time step, the values with it, and their errors for every time. `halvings` counts from the longest step.
    `cut_short` says that a shorter time step was wanted, but would have needed too large a state vector."""
    evolution: Evolution
    values: object
    errors: np.ndarray
    halvings: int
    cut_short: bool = False


def refine(evolution, times, values, target_error, halvings=1):
    """Choose the time step. `values(evolution, times)` are expectation values at the given times; if `times` is None, at the final time, with
    a look at the times shortly before it. An automatic time step is halved until the error is below the target, at least `halvings` times;
    one that was given stays, and is compared with half of it, or with a shorter one if half of it is still too coarse for the power law. The
    errors do not decrease with time. They are nan if the values with the shorter time step are too much work."""
    splitting = evolution.splitting
    if splitting is None:                    # a circuit
        found = values(evolution, [evolution.duration] if times is None else times)
        return Refined(evolution, found, no_errors(times), 0)
    reduction, longest = 2.0 ** splitting.order, evolution
    if splitting.automatic and times is None:            # for a series the times are given, and with them the longest time step
        longest = evolution.with_time_steps(LONGEST_AUTOMATIC_FACTOR)
    compared = times_to_compare(longest) if times is None else times
    needed = 1 if longest.splitting.coarseness <= 2 * COARSEST else min(MOST_HALVINGS, int(np.ceil(np.log2(longest.splitting.coarseness / COARSEST))))

    @lru_cache(maxsize=2)
    def halved(halvings):
        return longest.with_time_steps(0.5 ** halvings)

    def values_after(halvings):
        return values(halved(halvings), compared)

    def refined(result, error, number):
        errors, chosen = SAFETY * np.maximum.accumulate(error), halved(number)
        return Refined(chosen, result[-1:], errors[-1:], number) if times is None else Refined(chosen, result, errors, number)

    def can_be_coarser(halvings):
        """Not if the whole evolution is a single time step already."""
        return len(halved(halvings - 1)) < len(halved(halvings))

    def change_from_coarser(result, halvings):
        """For a single time. The change with half the time step can vanish there by accident, but then the one before it does not."""
        return result - values_after(halvings - 1) if len(compared) == 1 else np.zeros(1)

    def error_from(change, earlier):
        """From the last two changes. For a single time they have to follow the power law, with the same sign; otherwise the larger one counts."""
        if len(compared) > 1:
            return np.abs(change) / (reduction - 1)
        regular = (earlier * change >= 0) & (2 * np.abs(change) <= np.abs(earlier))
        largest = np.maximum(np.abs(change), np.abs(earlier))
        return np.where(regular, np.maximum(np.abs(change), np.abs(earlier) / reduction) / (reduction - 1), largest)

    if not splitting.automatic:
        given = values_after(0)
        needed += len(compared) == 1 and not can_be_coarser(0)
        try:
            error = np.abs(values_after(needed) - given) / (1 - reduction ** -needed)
        except TooLarge:
            return replace(refined(given, np.abs(given - given) + np.nan, 0), cut_short=True)
        return refined(given, np.maximum(error, np.abs(change_from_coarser(given, 0)) / (reduction - 1)), 0)
    halvings, found = max(halvings, needed), None
    confirmed = len(compared) > 1 or can_be_coarser(halvings - 1)      # otherwise there is only one change, which may vanish by accident
    coarse = values_after(halvings - 1)
    change = change_from_coarser(coarse, halvings - 1)
    while True:
        try:
            fine = values_after(halvings)
        except TooLarge:
            if found is None:
                raise
            return replace(found, cut_short=True)
        earlier, change = change, fine - coarse
        found = refined(fine, error_from(change, earlier), halvings)
        if (confirmed and found.errors.max() <= target_error) or halvings >= MOST_HALVINGS:
            return found
        coarse, halvings, confirmed = fine, halvings + 1, True


class Clusters:
    """Expectation values on small clusters of qubits around the strings of the observable, for the initial state and for a second one that is
    not at rest anywhere."""

    def __init__(self, expectation):
        self.expectation, gates = expectation, expectation.evolution.gates
        neighbours, self.states = {}, [expectation.initial_state, generic_state(expectation.initial_state, gates)]
        for qubits in {gate.qubits for gate in gates if len(gate.qubits) == 2}:
            for qubit, other in (qubits, qubits[::-1]):
                neighbours.setdefault(qubit, set()).add(other)
        self.neighbours = {qubit: sorted(others) for qubit, others in neighbours.items()}
        self.inserted = set()                # groups of inserted operators; without them, an echo would cancel in the cluster
        operators = []
        for gate in list(gates) + [None]:
            if gate is not None and gate.instantaneous:
                operators.append(gate.qubits)
            elif operators:
                self.inserted.add(frozenset(qubit for qubits in operators for qubit in qubits))
                operators = []
        self.strings = {}
        for string in expectation.observable.terms:
            if string:
                self.strings.setdefault(self.cluster_around([qubit for qubit, _ in string]), []).append(string)
        self.are_small = all(len(cluster) <= LARGEST_CLUSTER for cluster in self.strings)
        self.are_complete = all(set(self.neighbours.get(qubit, ())) <= set(cluster) for cluster in self.strings for qubit in cluster)

    def cluster_around(self, support):
        cluster = list(support)
        for operator in self.inserted:
            cluster += [qubit for qubit in self.path(support, operator) if qubit not in cluster]
        needed = len(cluster)
        for qubit in cluster:                    # the list grows during the loop, shell by shell
            if len(cluster) >= max(QUBITS_OF_A_CLUSTER, needed):
                break
            cluster += [other for other in self.neighbours.get(qubit, ()) if other not in cluster]
        return tuple(sorted(cluster[:max(QUBITS_OF_A_CLUSTER, needed)]))

    def path(self, support, operator):
        """The shortest way from the support to the operator; empty if there is none."""
        came_from, queue = dict.fromkeys(support), list(support)
        for qubit in queue:
            if qubit in operator:
                way = [qubit]
                while came_from[way[-1]] is not None:
                    way.append(came_from[way[-1]])
                return way
            for other in self.neighbours.get(qubit, ()):
                if other not in came_from:
                    came_from[other] = qubit
                    queue.append(other)
        return []

    def values(self, evolution, times):
        """One value for every time; the second state follows after the first."""
        gates_from, contents, solved, total = {}, {}, {}, np.zeros((len(self.states), len(times)))
        for index, gate in enumerate(evolution.gates):
            gates_from.setdefault(min(gate.qubits), []).append(index)
            contents.setdefault(id(gate.matrix), gate.matrix.tobytes())
        for cluster, strings in self.strings.items():
            number = {qubit: index for index, qubit in enumerate(cluster)}
            inside = [index for qubit in cluster for index in gates_from.get(qubit, ())
                      if all(other in number for other in evolution.gates[index].qubits)]
            gates = [evolution.gates[index].relabelled(number) for index in sorted(inside)]
            local = [tuple((number[qubit], letter) for qubit, letter in string) for string in strings]
            for row, state in enumerate(self.states):
                amplitudes = [state.single_qubit_states[qubit] for qubit in cluster]
                key = (tuple(local), b"".join(pair.tobytes() for pair in amplitudes),
                       tuple((contents[id(gate.matrix)], gate.qubits, gate.time) for gate in gates))
                if key not in solved:
                    problem = type(self.expectation)(Operator(dict.fromkeys(local, 1.0)), ProductState(amplitudes),
                                                     Evolution(gates, evolution.duration))
                    solved[key] = StateVector(problem).expectation_values(local, times)
                total[row] += solved[key] @ [self.expectation.observable.terms[string].real for string in strings]
        return total


def refine_on_clusters(expectation, times, target_error):
    """As refine(), without values. The errors are nan if the clusters would not be small, or if they could not tell what an echo does."""
    if expectation.evolution.splitting is None or not any(expectation.observable.terms):
        return Refined(expectation.evolution, None, no_errors(times), 0)
    clusters = Clusters(expectation)
    can_miss_an_echo = not clusters.are_complete and not clusters.inserted
    if not clusters.are_small or (can_miss_an_echo and undoes_itself(expectation.evolution.gates)):
        return Refined(expectation.evolution, None, no_errors(times) + np.nan, 0)
    return refine(expectation.evolution, times, lambda evolution, times: LargestChange(clusters.values(evolution, times)), target_error)


def no_errors(times):
    return np.zeros(1 if times is None else len(times))


class LargestChange:
    """Values for several initial states. The difference of two of them is the largest change of any state."""

    def __init__(self, values):
        self.values = values

    def __sub__(self, other):
        return np.abs(self.values - other.values).max(axis=0)

    def __getitem__(self, index):
        return self.values[:, index]


def number_of_steps(evolution):
    return len({gate.time for gate in evolution.gates if gate.generator is not None})


def error_of_a_derivative(evolution, derivative_with):
    """The error of the time step in a derivative. `derivative_with(factor)` is the derivative with time steps that are longer by the factor, or an
    array of derivatives, of which the one with the largest error counts, all from calculations of the same size. Longer steps cost less than shorter
    ones, which are used if longer ones are too coarse for the power law. A derivative can also vanish only because there are so few steps that
    the perturbation does not reach the observable, which longer steps do not show."""
    if evolution.splitting is None:
        return 0.0
    order, coarseness = evolution.splitting.order, evolution.splitting.coarseness
    derivative, steps = lru_cache(lambda factor: np.asarray(derivative_with(factor))), lru_cache(
        lambda factor: number_of_steps(evolution.with_time_steps(factor)))

    def can_be_compared(longer, shorter):
        return longer * coarseness <= COARSEST and steps(longer) < steps(shorter) and evolution.splitting.every_part_has_fewer_steps(longer)

    def error_from(longer, shorter):
        """The error with the given steps, if it is proportional to 1 / steps ** order. The number of steps is rounded up, so three become two."""
        expected = (steps(1) / steps(longer)) ** order - (steps(1) / steps(shorter)) ** order
        return np.abs(derivative(longer) - derivative(shorter)).max() / expected

    vanishes = abs(derivative(1).flat[0]) < ROUNDING
    if can_be_compared(2, 1) and not vanishes:
        errors = [error_from(2, 1)]                         # one change alone can be small by accident
        errors.append(error_from(4, 2) if can_be_compared(4, 2) else error_from(1, 0.5))
    else:
        halvings = 1 + vanishes if coarseness <= 2 * COARSEST else min(MOST_HALVINGS, int(np.ceil(np.log2(coarseness / COARSEST))) + vanishes)
        errors = [error_from(1, 0.5 ** halvings)]
        if steps(2) < steps(1) and not vanishes:
            errors.append(error_from(2, 1))
    return SAFETY * max(errors)
