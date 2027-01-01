"""Linked clusters: the expectation value in a large system from exact calculations on small windows of it.

Correlations spread at a finite speed, so for a while a local observable does not notice how large the system is. Its value is put together from
small windows around it, which grow along the couplings of the Hamiltonian, minus their overlaps (windows.py). This is exact up to the
correlations that do not fit into a window, and the change with the size of the windows shows how large they are.

That a value no longer changes with the windows can have other reasons, and four of them are taken care of:

- Around the observable the initial state may be at rest, for example in a polarized region, until something arrives from a distance. A second
  initial state is therefore followed as well, in which neighbouring qubits point in different directions, so that no symmetry keeps it at rest.
  It can say too much: in a magnet in a weak field, little gets from the edge of a window to the observable, but a lot does in the second state.
  How much a turned edge changes the value is then enough (tilted_edges.py).
- Larger windows can hold the same surroundings of the observable, for example if they have grown at the edges of the lattice only. The families
  that are compared differ in the distance up to which every qubit shares a window with the observable.
- When the evolution undoes itself, as in an echo, every window finds the initial value, unless it holds what disturbs the echo. Such
  evolutions are not treated in this way if they are recognized. In the others, for example an echo made with pulses, the qubits of a window
  lose their entanglement again. The estimated error is divided by the smallest fraction of the entanglement that was left at any time, because
  what the windows missed during the echo stays missing afterwards.
- Couplings that fall off slowly with the distance are taken in little by little, so that every family of windows adds only a small part of their
  influence. The change is therefore multiplied by the ratio of what is still left out to what was added (left_out.py).
"""
from copy import copy
from dataclasses import dataclass, field

import numpy as np

from .compiler import undoes_itself
from .embedded_windows import EmbeddedWindows, can_be_embedded
from .evolution import split_by_support
from .left_out import LeftOut, strengths_of
from .operators import Operator
from .second_state import LONG_PRODUCT, generic_state
from .tilted_edges import edges_of
from .window_problems import ROUNDING, WindowProblems
from .windows import TOLERANCE, Graph, WindowFamilies, region_of

FEWEST_FAMILIES = 3              # one small change can be an accident, so the error is known only after two of them,
MORE_SITES = 5                   # and after the windows have grown by so many sites, because a single site more changes little by itself.
MORE_SITES_ON_A_CHAIN = 2        # There, every further site leads further away from the observable, unless this is a long product.
SITES_WITHOUT_EFFORT = 16        # windows of this size are always tried, and larger ones with no more than so many updates as are allowed
SITES_FOR_THE_SECOND_STATE = 16  # In larger windows, the second initial state, which has no conserved quantity that would save work, is followed
UPDATES_FOR_THE_SECOND_STATE = 1e10, 2e11  # only if the given state alone would reach the target error, and if this takes no more updates of
                                           # amplitudes than this number, than there were for the given state, or than the next larger windows. The
                                           # larger number, about ten seconds on 8 processors, is for calculations that may take some time.
UPDATES_BEYOND_THE_USUAL_SIZE = 4e12       # for one family of windows that is larger than usual; a few minutes on 8 processors
UPDATES_UNLESS_SETTLING = 1e12             # the same if the last change of the value was not below the target; a minute
SHARE_FOR_A_BETTER_ERROR = 0.5   # if the target is out of reach, the second state may take this part of the work for the given one to say how far,
UPDATES_FOR_A_BETTER_ERROR = 1e11          # or so many updates
PROMISING = 3                    # the edges of the largest windows are turned only if in smaller ones the change was below so many times the target
AT_REST = 1e-6                   # The given state counts as at rest if its values change by less than this share of those of the second state.
SHARE_OF_THE_CHANGE_BEFORE = 0.25
TIMES_ON_THE_WAY = 8
SITES_FOR_THE_TIME_STEP = 12     # largest windows on which the error of the time step is measured, if they do not hold everything
SITES_FOR_THE_ENTANGLEMENT = 12  # windows of this size show whether the qubits lose their entanglement again
LEAST_ENTANGLEMENT = 0.01        # if a smaller fraction of it is left, the windows say nothing about the derivatives
UPDATES_FOR_A_DERIVATIVE = 5e9   # of amplitudes, for the value in windows that are only needed for a derivative; it takes about ten times as many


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
        self.families, self.sizes, self.scale, self.is_for_a_derivative = families, list(sizes), scale, perturbation is not None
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

    def change_of_both(self, given, second, own_fall=None, hidden=None, from_the_edge=np.inf):
        """The larger one of the changes for the two initial states. If the second state was not followed in the largest windows, its change is
        assumed to have fallen there like the one of the given state, but no faster than it fell itself in as many families before, or than
        `own_fall` if this is known from another quantity. If the given state is at rest, nothing else tells how much is missing, and the change of
        the second state can be small by accident. A part of its change one family before then counts as well. A derivative that has changed in
        small windows is not at rest, although it may have settled long ago. The influence of the edge counts instead of the second state if it
        is smaller."""
        change, change_of_second, missing = self.change(given), self.change(second, hidden=hidden), len(given) - len(second)
        given_before, second_before = self.change(given, len(second) - 1), self.change(second, max(-1 - missing, -len(second)), hidden)
        if missing and all(np.isfinite(changes).all() for changes in (change, change_of_second, given_before, second_before)):
            change_until, second_until, given_before, second_before = (
                np.maximum.accumulate(changes) for changes in (change, change_of_second, given_before, second_before))
            small = 0.01 * second_until + self.rounding                # a state at rest does not say how fast the change falls
            if own_fall is None:
                own_fall = second_until / np.maximum(second_before, self.rounding)
            change_of_second = change_of_second * np.minimum(1, np.maximum((change_until + small) / (given_before + small), own_fall))
        one_before = self.change(second, len(second) - 2, hidden) if len(second) > 1 else np.inf
        moved = np.nan_to_num(np.abs(np.diff(given, axis=0))).max(axis=0, initial=0.0) if self.is_for_a_derivative else change
        at_rest = np.maximum.accumulate(moved) <= np.maximum(self.rounding, AT_REST * np.maximum.accumulate(change_of_second))
        change_of_second = np.where(at_rest & np.isfinite(one_before), np.maximum(change_of_second, SHARE_OF_THE_CHANGE_BEFORE * one_before),
                                    change_of_second)
        return np.maximum(change, np.minimum(change_of_second, np.maximum.accumulate(np.broadcast_to(from_the_edge, change.shape))))

    def errors(self, given, second, entanglement_left, own_fall=None, hidden=None, from_the_edge=np.inf):
        """The errors of the last values in the history `given` for every time. `second` is the history for the second initial state, `hidden` what
        its changes do not show, and `from_the_edge` the influence of the edge of the windows. What did not fit into the windows does not come back
        later, so the largest change up to then counts."""
        largest = np.maximum.accumulate(self.change_of_both(given, second, own_fall, hidden, from_the_edge))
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
    from_the_edge: np.ndarray = field(default=np.inf, repr=False)      # influence of the edge of the windows, as far as it is known
    target_error: float = np.inf
    most_updates: float = np.inf                   # of amplitudes, that were allowed for a family
    with_other_steps: dict = field(default_factory=dict, repr=False)
    sizes_for: dict = field(default_factory=dict, repr=False)                      # the families that a derivative needed

    @property
    def sizes(self):
        """The largest number of sites of the windows, for every family."""
        return self.comparison.sizes

    def is_little_work(self, size):
        """Whether windows of this size may be added for a derivative."""
        given = self.problems[0]
        return given.families.is_manageable(size) and given.updates_needed(size) <= UPDATES_FOR_A_DERIVATIVE and (
            size <= SITES_WITHOUT_EFFORT or given.updates_needed(size) <= self.most_updates)

    def derivative(self, perturbation, memory_limit):
        """The derivative of the value at the last time, and its error. The parts of the perturbation that share no window with the observable
        are missing in the value. The second problem shows whether they matter, because there the perturbation acts everywhere. It takes two
        states, so the largest windows of the value may not fit into the memory; then they are left out. A derivative can also need larger windows
        than the value. They grow until its error is below the target as well, as long as this is little work. It can settle too early as well, before
        something arrives from outside. So its error is not smaller than that of the value in the same windows, times the duration."""
        given, second = self.problems
        families, evolution = given.families, given.expectation.evolution
        sizes = [size for size in self.sizes if given.bytes_for_a_derivative(size, perturbation) <= memory_limit] or self.sizes[:1]
        self.sizes_for[key_of(perturbation)] = sizes
        everywhere, larger = spread_out(perturbation, evolution.gates), iter([size for size in families.sizes if size > sizes[-1]])
        comparison = Comparison(given.expectation, families, sizes, evolution.duration * everywhere.size(),
                                strengths_of(split_by_support(perturbation), evolution.duration))
        of_given, of_second, strongest = [], [], max(part.size() for part in split_by_support(perturbation).values())
        while not families.is_whole(sizes[-1]):
            comparison.sizes = list(sizes)
            of_given += [given.derivative(size, perturbation, memory_limit) for size in sizes[len(of_given):]]
            for size in sizes[len(of_second):]:
                too_short = not of_second or comparison.first_compared(len(of_second) - 1) is None
                if (size > SITES_FOR_THE_SECOND_STATE and not too_short) or second.bytes_for_a_derivative(size, everywhere) > memory_limit:
                    break
                of_second.append(second.derivative(size, everywhere, memory_limit))
            left, error = self.entanglement_left[-1:], np.inf
            if left > LEAST_ENTANGLEMENT and of_second:
                own_fall = self.fall_of_the_second_state(sizes, len(of_second), memory_limit)
                error = max(float(comparison.errors(of_given, of_second, left, own_fall)[-1]),
                            self.error_of_the_value(sizes, len(of_second)) * evolution.duration * strongest)
            size = next(larger, None)
            if (error <= self.target_error or left <= LEAST_ENTANGLEMENT or size is None or not self.is_little_work(size) or
                    given.bytes_for_a_derivative(size, perturbation) > memory_limit):
                return float(np.nan_to_num(of_given[-1][-1])), error
            sizes.append(size)
        return float(given.derivative(sizes[-1], perturbation, memory_limit)[-1]), 0.0

    def error_of_the_value(self, sizes, followed):
        """In windows of these sizes, which can be others than for the value, when the second state is followed in the first ones."""
        if sizes == self.sizes:
            return float(self.window_errors[-1])
        (given, second), comparison = self.problems, copy(self.comparison)
        comparison.sizes, from_the_edge = sizes, self.from_the_edge if sizes[-1] >= self.sizes[-1] else np.inf        # it falls in larger windows
        return float(comparison.errors([given.value(size) for size in sizes], [second.value(size) for size in sizes[:followed]],
                                       self.entanglement_left, hidden=second.hidden_changes(sizes[:followed]), from_the_edge=from_the_edge)[-1])

    def fall_of_the_second_state(self, sizes, followed, memory_limit):
        """How fast the value for the second state settled in the windows in which its derivative is not followed. None if there are none, or if it
        is too much work."""
        second, comparison = self.problems[1], copy(self.comparison)
        if followed == len(sizes) or any(size not in self.sizes[:len(self.histories[1])] and (
                second.bytes_needed(size) > memory_limit or second.updates_needed(size) > UPDATES_FOR_THE_SECOND_STATE[0]) for size in sizes):
            return None
        comparison.sizes, values = sizes, [second.value(size) for size in sizes]
        return comparison.change(values)[-1] / max(comparison.change(values, followed - 1)[-1], comparison.rounding)

    def derivative_in_small_windows(self, expectation, perturbation, memory_limit):
        """For the same problem with other time steps, and for the given and the second initial state. The largest windows are not needed to see what
        the steps change, unless they hold everything; those that hold a part of the perturbation together with the observable are. The second value
        is nan if there is not enough memory for it."""
        if expectation not in self.with_other_steps:
            self.with_other_steps[expectation] = self.problems if expectation.evolution is self.problems[0].expectation.evolution else (
                both_problems(expectation, self.problems[0].times[-1:], self.problems[0].families, memory_limit))
        (given, second), sizes = self.with_other_steps[expectation], self.sizes_for.get(key_of(perturbation), self.sizes)
        if given.families.is_whole(sizes[-1]):
            return given.derivative(sizes[-1], perturbation, memory_limit)
        small = [size for size in sizes if size <= SITES_FOR_THE_TIME_STEP] or sizes[:1]
        for size in small[-1:] + [size for size in sizes if size > small[-1]]:
            value = given.derivative(size, perturbation, memory_limit)
            if not np.isnan(value[-1]):
                fits = second.bytes_for_a_derivative(size, perturbation) <= memory_limit
                return np.append(value[-1:], second.derivative(size, perturbation, memory_limit)[-1:] if fits else np.nan)
        return np.zeros(2)


def key_of(operator):
    return frozenset(operator.terms.items())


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
    """The windows for the initial state, and for a second one that is not at rest anywhere, in the mean field of their surroundings if the couplings
    allow it."""
    second = type(expectation)(expectation.observable, generic_state(expectation.initial_state, expectation.evolution.gates, expectation.observable),
                              expectation.evolution)
    windows = [WindowProblems(problem, times, families, memory_limit) for problem in (expectation, second)]
    return tuple(map(EmbeddedWindows, windows)) if can_be_embedded(windows[0]) else tuple(windows)


def times_on_the_way(evolution):
    """The final time, and some ends of time steps before it."""
    ends = sorted({gate.time for gate in evolution.gates} | {evolution.duration})
    return np.array([ends[index] for index in sorted({round(position) for position in np.linspace(0, len(ends) - 1, TIMES_ON_THE_WAY + 1)})])


def compute(expectation, times, families, sizes, target_error, memory_limit, problems=None, only_the_end=False,
            largest_unless_settling=np.inf, most_updates=np.inf):
    """Let the windows grow until the values settle, the sizes or the memory are used up, or a family takes more than `most_updates`. `problems` are
    those of an earlier call for the same expectation value and times; their windows are not computed again. `only_the_end` says that the values on
    the way are not wanted. Beyond `largest_unless_settling` sites the windows grow only if they take no more than UPDATES_UNLESS_SETTLING, or than
    UPDATES_BEYOND_THE_USUAL_SIZE if the last change was below the target already. `most_updates` also limits what the second state and the
    edges may take."""
    given, second = problems or both_problems(expectation, times, families, memory_limit)
    comparison, histories, errors, left = Comparison(expectation, families), ([], []), np.zeros(len(times)), np.ones(len(times))
    wanted, updates = slice(-1 if only_the_end else 0, None), [0.0, 0.0]            # for the given state, and for the second one in large windows
    edges, from_the_edge = None if comparison.has_long_products else edges_of(given), np.inf

    def is_affordable(size, settling=True):
        return (size <= largest_unless_settling or families.is_whole(size) or
                given.updates_needed(size) <= (UPDATES_BEYOND_THE_USUAL_SIZE if settling else UPDATES_UNLESS_SETTLING))

    def judged():
        hidden = second.hidden_changes(comparison.sizes[:len(histories[1])])
        return comparison.errors(*histories, left, hidden=hidden, from_the_edge=from_the_edge)

    def is_in_doubt(errors):
        """Whether the values have settled, and only the other state or the edge says that something may be missing."""
        return (settled & (errors > target_error))[wanted].any()

    def edges_are_promising(size, next_step):
        """Turning the edges is at least four times the work of the value. In small windows this is little, and in larger ones it is less than the
        next step. For the last ones, the influence of the edges in the windows before should not have been far above the target."""
        if edges is None or edges.bytes_needed(size) > memory_limit:
            return False
        updates = edges.updates_needed(size)
        if size <= SITES_FOR_THE_SECOND_STATE or updates <= min(next_step, most_updates):
            return True
        known = ([size for size in comparison.sizes if size in edges.found] or
                 [size for size in comparison.sizes if size <= SITES_FOR_THE_SECOND_STATE])
        return (updates <= min(UPDATES_BEYOND_THE_USUAL_SIZE, most_updates) and bool(known) and
                edges.influence(known[-1])[wanted].max() <= PROMISING * target_error)

    def follow(second, most_updates, is_useful):
        """The errors after the second state has been followed in more of the windows, as long as this is useful and not too much work."""
        found = errors
        for missing in comparison.sizes[len(histories[1]):]:
            needed = second.updates_needed(missing)
            if not is_useful(found) or second.bytes_needed(missing) > memory_limit or updates[1] + needed > most_updates:
                break
            updates[1] += needed
            histories[1].append(second.value(missing))
            found = judged()
        return found

    for size, larger in zip(sizes, [*sizes[1:], None]):
        whole = families.is_whole(size)                    # then nothing is missing, and there is nothing to compare
        too_short = not histories[1] or comparison.first_compared(len(histories[1]) - 1) is None
        follow_second = not whole and (size <= SITES_FOR_THE_SECOND_STATE or too_short)
        settling = len(histories[0]) > 1 and np.abs(histories[0][-1] - histories[0][-2])[wanted].max() <= target_error
        if not families.is_manageable(size) or not is_affordable(size, settling):
            break
        needed = given.updates_needed(size)
        if given.bytes_needed(size) > memory_limit or (follow_second and second.bytes_needed(size) > memory_limit) or (
                size > SITES_WITHOUT_EFFORT and needed > most_updates):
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
        errors, settled = judged(), comparison.errors(histories[0], histories[0], left) <= target_error
        next_step = given.updates_needed(larger) if is_in_doubt(errors) and larger and families.is_manageable(larger) and is_affordable(larger) else 0
        if len(histories[1]) < len(histories[0]) and is_in_doubt(errors):
            most = max(updates[0], next_step, *(min(number, most_updates) for number in UPDATES_FOR_THE_SECOND_STATE))
            errors = follow(second, most, is_in_doubt)
        if is_in_doubt(errors) and edges_are_promising(size, next_step):
            from_the_edge = edges.influence(size)
            errors = judged()
        if errors[wanted].max() <= target_error:
            break
    if comparison.sizes and not families.is_whole(comparison.sizes[-1]) and errors[wanted].max() > target_error:
        errors = follow(second, max(SHARE_FOR_A_BETTER_ERROR * updates[0], min(UPDATES_FOR_A_BETTER_ERROR, most_updates)),
                        lambda errors: (errors > comparison.errors(histories[0], histories[0], left))[wanted].any())
    if not comparison.sizes:
        return None
    return WindowSeries(histories[0][-1], errors, left, histories, comparison, (given, second), from_the_edge, target_error, most_updates)
