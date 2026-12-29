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
from dataclasses import dataclass, field

import numpy as np

from .compiler import undoes_itself
from .evolution import split_by_support
from .left_out import LeftOut, strengths_of
from .operators import Operator
from .second_state import LONG_PRODUCT, generic_state
from .window_problems import ROUNDING, WindowProblems
from .windows import TOLERANCE, Graph, WindowFamilies, region_of

FEWEST_FAMILIES = 3              # one small change can be an accident, so the error is known only after two of them,
MORE_SITES = 5                   # and after the windows have grown by so many sites, because a single site more changes little by itself.
MORE_SITES_ON_A_CHAIN = 2        # There, every further site leads further away from the observable, unless this is a long product.
SITES_FOR_THE_SECOND_STATE = 16  # In larger windows, the second initial state, which has no conserved quantity that would save work, is followed
UPDATES_FOR_THE_SECOND_STATE = 1e10        # only if the given state alone would reach the target error, and if this takes no more updates of
                                           # amplitudes than this number, than there were for the given state, or than the next larger windows.
UPDATES_BEYOND_THE_USUAL_SIZE = 4e12       # for one family of windows that is larger than usual; a few minutes on 8 processors
SHARE_FOR_A_BETTER_ERROR = 0.5   # if the target is out of reach, the second state may take this part of the work for the given one to say how far
TIMES_ON_THE_WAY = 8
SITES_FOR_THE_ENTANGLEMENT = 12  # windows of this size show whether the qubits lose their entanglement again
LEAST_ENTANGLEMENT = 0.01        # if a smaller fraction of it is left, the windows say nothing about the derivatives


def is_applicable(expectation):
    """Linked clusters are for time evolutions."""
    gates = expectation.evolution.gates
    return len(gates) > 0 and all(gate.generator is not None for gate in gates) and not undoes_itself(gates)


def window_families(expectation, largest_window, usual_window=None, is_known_to_fit=False):
    """The growing families of windows around the observable, with at most `largest_window` sites, of which those above `usual_window` are an
    addition. `is_known_to_fit` says that is_applicable() has been asked before."""
    if not is_known_to_fit and undoes_itself(expectation.evolution.gates):
        raise ValueError("linked clusters are not made for an echo: in a small window the evolution can cancel although it does not as a whole")
    graph = Graph(strengths_of_the_couplings(expectation.evolution))
    supports = [region_of(qubit for qubit, _ in string) for string in expectation.observable.terms if string]
    return WindowFamilies(graph, supports, largest_window, usual_window)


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
        are missing in the value. The second problem shows whether they matter, because there the perturbation acts everywhere. It takes two
        states, so the largest windows of the value may not fit into the memory; then they are left out."""
        given, second = self.problems
        sizes = [size for size in self.sizes if given.bytes_for_a_derivative(size, perturbation) <= memory_limit] or self.sizes[:1]
        if given.families.is_whole(sizes[-1]):
            return float(given.derivative(sizes[-1], perturbation, memory_limit)[-1]), 0.0
        everywhere, values = spread_out(perturbation, given.expectation.evolution.gates), self.histories[1][:len(sizes)]
        duration = given.expectation.evolution.duration
        comparison = Comparison(given.expectation, given.families, sizes, duration * everywhere.size(),
                                strengths_of(split_by_support(perturbation), duration))
        followed = sum(size <= SITES_FOR_THE_SECOND_STATE for size in sizes[:len(values)])
        if self.comparison.first_compared(followed - 1) is None:
            followed = len(values)
        own_fall = None
        if len(sizes) == len(values) > followed:             # how fast the value settled in the windows that are not used here
            own_fall = self.comparison.change(values)[-1] / max(self.comparison.change(values, followed - 1)[-1], self.comparison.rounding)
        histories = [[problem.derivative(size, operator, memory_limit) for size in sizes]
                     for problem, operator, sizes in ((given, perturbation, sizes), (second, everywhere, sizes[:followed]))]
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


def compute(expectation, times, families, sizes, target_error, memory_limit, problems=None, only_the_end=False, allowed=lambda size, updates: True,
            largest_unless_settling=np.inf):
    """Let the windows grow until the values settle, the sizes are used up, the memory is, or a family is not `allowed`. `problems` are those of
    an earlier call for the same expectation value and times; their windows are not computed again. `only_the_end` says that the values on the
    way are not wanted. Beyond `largest_unless_settling` sites the windows grow only if the last change was below the target already, and if they
    take no more than UPDATES_BEYOND_THE_USUAL_SIZE."""
    given, second = problems or both_problems(expectation, times, families, memory_limit)
    comparison, histories, errors, left = Comparison(expectation, families), ([], []), np.zeros(len(times)), np.ones(len(times))
    wanted, updates = slice(-1 if only_the_end else 0, None), [0.0, 0.0]            # for the given state, and for the second one in large windows

    def is_affordable(size):
        return size <= largest_unless_settling or families.is_whole(size) or given.updates_needed(size) <= UPDATES_BEYOND_THE_USUAL_SIZE

    def follow(second, most_updates, is_useful):
        """The errors after the second state has been followed in more of the windows, as long as this is useful and not too much work."""
        found = errors
        for missing in comparison.sizes[len(histories[1]):]:
            needed = second.updates_needed(missing)
            if not is_useful(found) or second.bytes_needed(missing) > memory_limit or updates[1] + needed > most_updates:
                break
            updates[1] += needed
            histories[1].append(second.value(missing))
            found = comparison.errors(*histories, left, hidden=second.hidden_changes(comparison.sizes[:len(histories[1])]))
        return found

    for size, larger in zip(sizes, [*sizes[1:], None]):
        whole = families.is_whole(size)                    # then nothing is missing, and there is nothing to compare
        too_short = not histories[1] or comparison.first_compared(len(histories[1]) - 1) is None
        follow_second = not whole and (size <= SITES_FOR_THE_SECOND_STATE or too_short)
        settling = len(histories[0]) > 1 and np.abs(histories[0][-1] - histories[0][-2])[wanted].max() <= target_error
        if not families.is_manageable(size) or (size > largest_unless_settling and not settling and not whole) or not is_affordable(size):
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
            next_step = given.updates_needed(larger) if larger and families.is_manageable(larger) and is_affordable(larger) else 0
            most = max(updates[0], UPDATES_FOR_THE_SECOND_STATE, next_step)
            errors = follow(second, most, lambda errors: (settled & (errors > target_error))[wanted].any())
        if errors[wanted].max() <= target_error:
            break
    if comparison.sizes and not families.is_whole(comparison.sizes[-1]) and errors[wanted].max() > target_error:
        errors = follow(second, SHARE_FOR_A_BETTER_ERROR * updates[0],
                        lambda errors: (errors > comparison.errors(histories[0], histories[0], left))[wanted].any())
    return WindowSeries(histories[0][-1], errors, left, histories, comparison, (given, second)) if comparison.sizes else None
