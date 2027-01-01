"""The way from an expectation value to its number.

There are five kinds of calculations: the complete state vector, exact windows around the observable (linked_cluster.py), a path tube in a large
window next to exact small ones (windowed_path_tube.py), a path tube for the whole problem (path_tube.py), and averages over random signs
(averaging.py). A Solver finds a suitable time step for each of them, collects the errors, and decides which one to use.
"""
import time as clock
import warnings
from dataclasses import replace
from functools import cached_property

import numpy as np

from . import averaging, compiler, linked_cluster, path_tube
from .flips import flips_that_conserve_ones
from .result import AveragingResult, LinkedClusterResult, PathTubeResult, StateVectorResult, TimeSeries, WindowedPathTubeResult, settings_of
from .sparse_state import MAX_QUBITS
from .state_vector import StateVector, TooLarge, bytes_needed, conserved_ones, size_of
from .time_step import COARSEST, Clusters, LargestChange, Refined, no_errors, refine, refine_on_clusters
from .windowed_path_tube import LargeWindowSolver
from .windows import sites_of
from .worldlines import number_events

METHODS = ("auto", "state_vector", "linked_clusters", "windowed_path_tube", "path_tube", "averaging")
UPDATES_WITHOUT_EFFORT = 2e9             # amplitudes times gates of a state vector that is computed before anything else is tried
LARGEST_WINDOW = 25                      # by default,
LARGEST_SETTLING_WINDOW = 28             # and this if it is cheap, or the last change of the value was already below the target,
LARGEST_CONSERVING_WINDOW = 30           # or this if the evolution conserves the number of ones, because then such windows need less memory
UPDATES_ON_WINDOWS_WITHOUT_EFFORT = 5e9  # for a family of windows, unless they are small
UPDATES_ON_SETTLING_WINDOWS = 5e10       # or no more than this if the last change of the value was already below the target
CONFIGURATIONS_WITHOUT_EFFORT = 1024     # then a path tube with so many configurations, before everything else
MOST_WORLDLINES = 24                     # unless the averaging engine is asked for by name
UPDATES_ON_WORLDLINES = 1e11             # as well; one or two minutes. The terms of an observable are averaged one by one
TARGET_WITHOUT_A_TARGET = 0.01           # for the time step, if only the number of configurations was given
SHARE_OF_THE_TIME_STEP = 0.25            # part of the target error that the time step may use up if there are other errors
SITES_FOR_THE_FIRST_TIME_STEP = 9        # windows on which the time step is chosen, before their final size is known


def known_error(result):
    return np.inf if np.isnan(result.estimated_error) else result.estimated_error


class Solver:
    def __init__(self, expectation, method, target_error, memory_limit, largest_window, max_configurations, qubits_per_group,
                 selection="path_tube", kept_worldlines=None, random_draws=None):
        self.expectation = expectation.with_flips(flips_that_conserve_ones(expectation.initial_state, expectation.evolution.gates))
        self.method, self.target, self.memory_limit = method, target_error, memory_limit
        self.max_configurations, self.qubits_per_group, self.selection = max_configurations, qubits_per_group, selection
        self.started, self.updates_allowed = clock.perf_counter(), 0
        conserving = conserved_ones(self.expectation.initial_state, self.expectation.evolution.gates) >= 0
        self.largest_window, self.largest_unless_settling = (
            (LARGEST_CONSERVING_WINDOW if conserving else LARGEST_SETTLING_WINDOW, LARGEST_WINDOW) if largest_window is None
            else (largest_window, largest_window))
        self.largest_window_is_automatic = largest_window is None
        self.larger_windows_help = True          # unless one that is even larger, with a path tube, has shown that they do not reach the target
        self.kept_worldlines, self.random_draws = kept_worldlines, random_draws
        self.times = None                # those of a time series; None for the value at the end
        self.windows = self.step = None  # the largest windows so far, and the time step for them and for the path tube

    @cached_property
    def families(self):
        """The windows, or None if they are not suitable. They take a while to find, and a small problem does not need them."""
        if self.on_windows_only or (self.method != "state_vector" and linked_cluster.is_applicable(self.expectation)):
            return linked_cluster.window_families(self.expectation, self.largest_window, min(LARGEST_WINDOW, self.largest_window),
                                                  is_known_to_fit=not self.on_windows_only)
        return None

    @property
    def on_windows_only(self):
        """Whether windows are asked for by name."""
        return self.method in ("linked_clusters", "windowed_path_tube")

    @property
    def sizes(self):
        """Of the windows, from small to large"""
        return self.families.sizes if self.families else []

    # ---- the value at the end of the evolution ----------------------------------------------------------------------------------------

    def result(self):
        if self.method == "state_vector" or self.no_windows_needed():
            return self.complete_state()[0]
        if self.method == "linked_clusters":
            return self.on_windows()[0]
        if self.method == "windowed_path_tube":
            return self.in_a_large_window(needed=True)[0]
        if self.method == "path_tube":
            return self.in_a_path_tube(needed=True)[0]
        if self.method == "averaging":
            return self.on_worldlines(needed=True)[0]
        # First with little effort, then with as much as is allowed.
        candidates = []
        for attempt in (lambda: self.complete_state(UPDATES_WITHOUT_EFFORT), lambda: self.on_windows(UPDATES_ON_WINDOWS_WITHOUT_EFFORT),
                        lambda: self.on_windows(UPDATES_ON_SETTLING_WINDOWS if self.windows_settle() else UPDATES_ON_WINDOWS_WITHOUT_EFFORT),
                        lambda: self.in_a_path_tube(CONFIGURATIONS_WITHOUT_EFFORT),
                        lambda: self.on_windows(self.updates_instead_of_a_large_window()), self.in_a_large_window,
                        lambda: self.on_windows() if self.larger_windows_help else (None, False), self.complete_state,
                        lambda: self.on_worldlines(MOST_WORLDLINES, to_beat=min(map(known_error, candidates), default=np.inf)),
                        self.in_a_path_tube):
            result, is_final = attempt()
            if is_final:
                return result
            if result is not None:
                candidates.append(result)
        if not candidates:
            return self.in_a_path_tube(needed=True)[0]
        return min(candidates, key=known_error)

    # Each of the following five returns a result, or None if this kind of calculation is not suitable, and whether the result is final. It is
    # if the target has been reached, or if only a time step shorter than the given one could improve it.

    def complete_state(self, most_updates=np.inf):
        step, amplitudes = self.solve_whole(most_updates)
        if step is None:
            return None, False
        result = self.finished(StateVectorResult, step, step.values[0], 0.0, 0.0, [(amplitudes, float(step.values[0]), 0.0)], amplitudes)
        return result, result.converged or not step.cut_short

    def on_windows(self, most_updates=np.inf):
        self.solve_windows(most_updates)
        if self.windows is None:
            return None, False
        values = [float(values[-1]) + self.expectation.constant for values in self.windows.histories[0]]
        changes = [np.inf] + [abs(change) for change in np.diff(values).tolist()]
        result = self.finished(LinkedClusterResult, self.step, values[-1], 0.0, self.windows.window_errors[-1],
                               list(zip(self.windows.sizes, values, changes)), self.windows.sizes[-1], self.windows,
                               largest_window=self.windows.sizes[-1])
        return result, result.window_error <= self.left_over()

    def updates_instead_of_a_large_window(self):
        """Exact windows come first if they take less time than one with path tubes."""
        windows = self.large_windows()
        return windows.updates_that_take_as_long(self.left_over()) if windows is not None and windows.is_suitable() else np.inf

    def large_windows(self):
        return None if self.windows is None else LargeWindowSolver(self.windows, self.memory_limit, self.qubits_per_group, self.selection)

    def in_a_large_window(self, needed=False):
        """Next to the exact windows that take little effort. Not suitable if it is not needed and takes too many path tubes, or if they discard too
        much."""
        if needed:
            self.solve_windows(UPDATES_ON_SETTLING_WINDOWS if self.largest_window_is_automatic else np.inf)
        windows = self.large_windows()
        if windows is None or not (needed or windows.is_suitable()):
            return None, False
        found = windows.compute(self.left_over(), self.max_configurations, only_if_promising=not needed)
        if found is None:
            return self.on_windows() if needed else (None, False)
        values = [value + self.expectation.constant for value in found.values]
        changes = [np.inf] + [abs(change) for change in np.diff(values).tolist()]
        result = self.finished(WindowedPathTubeResult, self.step, values[-1], found.truncation_error, found.window_error,
                               list(zip(found.sizes, values, changes)), found.window_size, self.windows, found.configurations, found.discarded_weight,
                               largest_window=found.window_size, **self.tube_settings(found.configurations))
        self.larger_windows_help = self.target is None or found.window_error <= self.left_over()
        return result, bool(result.converged)

    def in_a_path_tube(self, most_configurations=np.inf, needed=False):
        """Not suitable if it is not needed and there is no reliable estimate of the error, for lack of memory."""
        step = self.time_step_for_the_path_tube()
        problem = self.as_given(step.evolution)
        plan = problem.simulation_plan(self.qubits_per_group)
        limit = min(most_configurations, plan.largest_number_of_configurations(self.max_configurations, self.memory_limit))
        if not needed and (plan.active_qubits > MAX_QUBITS or limit < path_tube.FIRST_CONFIGURATIONS):
            return None, False

        on_windows = self.windows and (float(self.windows.values[-1]) + self.expectation.constant, float(self.windows.window_errors[-1]))
        found = path_tube.converge(problem, plan, self.left_over(), limit, self.selection, on_windows, most_configurations < np.inf)
        configurations, value, error = found.history[-1]
        result = self.finished(PathTubeResult, step, value, error, 0.0, found.history, configurations, found.run.discarded_weight,
                               found.run.value_shift, found.run, found.previous_run,
                               path_tube.Repetition(problem, self.qubits_per_group, self.selection),
                               configurations if self.target else limit,
                               **self.tube_settings(configurations))
        return result, self.target is not None and error <= self.left_over()

    def on_worldlines(self, most_worldlines=None, needed=False, to_beat=np.inf):
        """If it is not needed, only for circuits: in short time steps, signs that are drawn again and again have little effect. It is given up if
        its error exceeds the one to beat, or if it would take too long."""
        if not needed and self.expectation.evolution.splitting is not None:
            return None, False
        step = self.time_step_for_the_path_tube()
        problem = self.as_given(step.evolution)
        if compiler.has_unmarked_echo(number_events(problem.evolution.gates)[0]):
            if not needed:
                return None, False
            warnings.warn("the evolution undoes itself, but not with the gates of evolution.adjoint(), so the signs differ between the two ways and "
                          "the worldlines that are not kept make the echo look weaker", stacklevel=4)
        try:
            # Every part has its own random numbers, so that their statistical errors are independent.
            averages = [averaging.Averaging(part, self.memory_limit, self.max_configurations, seed, self.random_draws)
                        for seed, part in enumerate(averaging.parts_of_the_observable(problem))]
            target, found = (self.left_over() or 0.0) / max(1, len(averages)), []
            for average in averages:
                if isinstance(self.kept_worldlines, list):
                    found.append(average.fixed(self.kept_worldlines))
                else:
                    found.append(average.grow(target, self.kept_worldlines or most_worldlines, np.inf if needed else UPDATES_ON_WORLDLINES))
                if not needed and sum(part.worldline_error for part in found) >= to_beat:
                    return None, False
                if self.random_draws:
                    average.draw_more(found[-1], draws=self.random_draws)
                elif target:
                    average.draw_more(found[-1], max(averaging.SHARE_OF_THE_DRAWS * target, target - found[-1].worldline_error))
                updates = sum(average.updates for average in averages) / len(found) * len(averages)
                if not needed and len(found) < len(averages) and updates > UPDATES_ON_WORLDLINES:
                    return None, False
        except TooLarge as error:
            if needed:
                raise ValueError(str(error)) from None
            return None, False
        value = self.expectation.constant + sum(part.value for part in found)
        statistical = float(np.sqrt(sum(part.statistical_error ** 2 for part in found)))
        last = (max((len(part.kept) for part in found), default=0), value, float(sum(part.worldline_error for part in found) + statistical))
        history = [(size, self.expectation.constant + value, error) for size, value, error in averages[0].history] if len(found) == 1 else [last]
        kept = [[average.worldlines.qubits[line] for line in part.kept] for average, part in zip(averages, found)]
        draws, most = max((len(part.values) for part in found), default=0), max(kept, key=len, default=[])
        sizes = dict(kept_worldlines=most if len(kept) == 1 else len(most))             # every term of the observable has its own
        if draws > 1:                                                                   # one is enough if all worldlines are kept
            sizes["random_draws"] = draws
        result = self.finished(AveragingResult, step, value, last[2], 0.0, history, most, statistical, draws, **sizes)
        return result, bool(result.converged)

    def as_given(self, evolution):
        """The problem in the given names of the states 0 and 1. The path tube is shown to the user, and has no use for other names."""
        return self.expectation.with_evolution(evolution).with_flips(self.expectation.flipped_qubits)

    def finished(self, kind, step, value, truncation_error, window_error, convergence, *details, **sizes):
        """`sizes` are the arguments of compute() that would ask for a calculation of this size."""
        errors = [float(error) for error in (truncation_error, window_error, step.errors[0])]
        exact = kind in (StateVectorResult, LinkedClusterResult, WindowedPathTubeResult)
        problem = self.expectation.with_evolution(step.evolution) if exact else self.as_given(step.evolution)
        return kind(float(value), sum(errors), None if self.target is None else bool(sum(errors) <= self.target), *errors, convergence,
                    clock.perf_counter() - self.started, settings_of(kind._method, step.evolution, self.memory_limit, **sizes), problem,
                    self.memory_limit, *details)

    def tube_settings(self, configurations):
        return dict(max_configurations=configurations, selection=self.selection, qubits_per_group=self.qubits_per_group)

    # ---- a time series --------------------------------------------------------------------------------------------------------------

    def time_series(self):
        evolution = self.expectation.evolution
        times = np.array(sorted({0.0} | {gate.time for gate in evolution.gates}))
        self.times = times[np.append(np.diff(times) > evolution.time_tolerance, True)]      # an operator at time 0 is applied before the first value
        if self.method in ("auto", "state_vector") or self.no_windows_needed():
            step, amplitudes = self.solve_whole(UPDATES_WITHOUT_EFFORT if self.method == "auto" else np.inf)
            if step is None:
                self.solve_windows()
                if self.windows is None or self.windows.window_errors.max() > self.left_over():
                    step, amplitudes = self.solve_whole()
            if step is not None:
                return self.finished_series(step.values, step.errors, f"complete state vector with {amplitudes} amplitudes",
                                            settings_of("state_vector", step.evolution, self.memory_limit))
        if self.method == "linked_clusters":
            self.solve_windows()
        if self.windows is not None:
            return self.finished_series(self.windows.values + self.expectation.constant, self.windows.window_errors + self.step.errors,
                                        f"exact windows of up to {self.windows.sizes[-1]} qubits",
                                        settings_of("linked_clusters", self.step.evolution, self.memory_limit, largest_window=self.windows.sizes[-1]))
        self.step = self.time_step_for_the_path_tube()
        problem = self.as_given(self.step.evolution)
        limit = problem.simulation_plan(self.qubits_per_group).largest_number_of_configurations(self.max_configurations, self.memory_limit)
        values, errors, configurations = path_tube.series(problem, self.times, self.left_over(), limit, self.qubits_per_group)
        return self.finished_series(values, errors + self.step.errors, f"path tube of {configurations} configurations",
                                    settings_of("path_tube", self.step.evolution, self.memory_limit, max_configurations=configurations,
                                                qubits_per_group=self.qubits_per_group))

    def finished_series(self, values, errors, description, settings):
        converged = None if self.target is None else errors <= self.target
        return TimeSeries(self.times, values, errors, converged, description, clock.perf_counter() - self.started, settings)

    # ---- time steps, state vectors and windows ----------------------------------------------------------------------------------------

    def left_over(self):
        """The part of the target error that the time step leaves to the other errors."""
        return self.target and max(self.target / 2, self.target - np.nan_to_num(self.step.errors).max())

    def solve_whole(self, most_updates=np.inf):
        """The time step with the values, and the number of amplitudes. (None, 0) if the state vector takes too much memory or too many updates
        of amplitudes; for method="state_vector", this is an error."""
        expectation, found = self.expectation, {}
        strings = [string for string in expectation.observable.terms if string]
        coefficients = np.array([expectation.observable.terms[string].real for string in strings])

        def values(evolution, times):
            problem, number = expectation.with_evolution(evolution).reduced(on_the_way=len(times) > 1)
            gates = problem.evolution.gates
            amplitudes, needed = size_of(problem.initial_state, gates)
            if needed > self.memory_limit:
                raise TooLarge(f"the state vector has {amplitudes:.3g} amplitudes and needs {needed / 1e9:.3g} GB, more than memory_limit")
            if amplitudes * sum(len(gate.qubits) == 2 for gate in gates) > most_updates:
                raise TooLarge("the state vector takes longer than wanted")
            found["amplitudes"] = amplitudes
            local = [tuple((number[qubit], letter) for qubit, letter in string) for string in strings]
            return expectation.constant + StateVector(problem).expectation_values(local, times) @ coefficients

        try:
            step = refine(expectation.evolution, self.times, values, self.target)
        except TooLarge as error:
            if self.method == "state_vector":
                raise ValueError(str(error)) from None
            return None, 0
        if step.cut_short and np.isnan(step.errors).any():
            step = replace(step, errors=refine_on_clusters(expectation, self.times, self.target).errors)
        return step, found["amplitudes"]

    def no_windows_needed(self):
        """Whether windows are asked for, but the observable is a constant, so that nothing is left of the problem."""
        return self.on_windows_only and not self.families.supports

    def windows_for_the_time_step(self, sizes, most_sites):
        """The largest one of the growing sizes that is not above `most_sites`. None if it is still too small to tell how much depends on the
        windows: then the qubits in them may have too few partners for an error of the time step."""
        sizes = [size for number, size in enumerate(sizes) if (size <= most_sites or number == 0) and self.fits(size)]
        if not sizes:                                      # also if no windows were made at all
            return None
        comparison = linked_cluster.Comparison(self.expectation, self.families, sizes)
        return sizes[-1] if self.families.is_whole(sizes[-1]) or comparison.first_compared(len(sizes) - 1, 0) is not None else None

    def fits(self, size):
        """Whether the windows of a family can be solved within the memory: for the given state, and if they are not whole, for a second one."""
        ones = conserved_ones(self.expectation.initial_state, self.expectation.evolution.gates) if self.families.is_whole(size) else -1
        return self.families.is_manageable(size) and bytes_needed(size, ones if ones < 0 else min(ones, size // 2)) <= self.memory_limit

    def sites_for_the_time_step(self):
        """All of the windows if they hold everything, or if the given time step is so coarse that something far away can matter."""
        splitting = self.expectation.evolution.splitting
        coarse = splitting and not splitting.automatic and splitting.coarseness > COARSEST
        return np.inf if coarse or self.families.is_whole(self.windows.sizes[-1]) else linked_cluster.SITES_FOR_THE_TIME_STEP

    def time_step(self, size=None, halvings=1):
        """The time step for a calculation in which it is not the only source of errors. It is chosen on windows of the given size, or on
        clusters of qubits."""
        share = (self.target or TARGET_WITHOUT_A_TARGET) * SHARE_OF_THE_TIME_STEP
        if size is None:
            return refine_on_clusters(self.expectation, self.times, share)
        if self.expectation.evolution.splitting is None:
            return Refined(self.expectation.evolution, None, no_errors(self.times), 0)

        def values(evolution, times):
            problems = linked_cluster.both_problems(self.expectation.with_evolution(evolution), times, self.families, self.memory_limit)
            whole = self.families.is_whole(size)                       # then the initial state alone tells everything
            return LargestChange(np.array([problem.value(size) for problem in problems[:1 if whole else 2]]))

        return refine(self.expectation.evolution, self.times, values, share, halvings)

    def time_step_for_the_path_tube(self):
        """The time step for windows, if there is one already. Its error is measured around the observable, so it is unknown if a given time step
        is too coarse for couplings elsewhere."""
        size, splitting = self.windows_for_the_time_step(self.sizes, linked_cluster.SITES_FOR_THE_TIME_STEP), self.expectation.evolution.splitting
        self.step = self.step or self.time_step(size)
        if splitting and not splitting.automatic and splitting.coarseness > COARSEST:
            measured_on = Clusters(self.expectation).strings if size is None else map(sites_of, self.families.windows(size))
            around = {qubit for sites in measured_on for qubit in sites}
            if any(coarseness > COARSEST for qubit, coarseness in splitting.coarseness_at.items() if qubit not in around):
                return replace(self.step, errors=self.step.errors + np.nan)
        return self.step

    def windows_settle(self):
        history = [] if self.windows is None else self.windows.histories[0]
        return len(history) > 1 and abs(history[-1][-1] - history[-2][-1]) <= self.left_over()

    def solve_windows(self, most_updates=np.inf):
        """Find self.windows, and self.step with its errors, measured on windows as well. Smaller windows from an earlier call are used again."""
        sizes = self.sizes
        nothing_left = (self.windows is not None and all(len(history) == len(sizes) for history in self.windows.histories) and
                        self.updates_allowed >= linked_cluster.UPDATES_BEYOND_THE_USUAL_SIZE)      # or the edges were too much work before
        if nothing_left or most_updates <= self.updates_allowed:
            return
        self.updates_allowed = most_updates
        if self.windows is None:
            measured_on = self.windows_for_the_time_step(sizes, SITES_FOR_THE_FIRST_TIME_STEP)
            self.step = self.time_step(measured_on)
        else:
            measured_on = self.windows_for_the_time_step(self.windows.sizes, self.sites_for_the_time_step())
        small = [size for size in sizes if size <= linked_cluster.SITES_FOR_THE_TIME_STEP]
        stages = [small, sizes] if small and small != sizes else [sizes]          # large windows are computed when the time step is settled
        while stages[0]:
            evolution = self.step.evolution
            self.windows = linked_cluster.compute(self.expectation.with_evolution(evolution),
                                                  linked_cluster.times_on_the_way(evolution) if self.times is None else self.times,
                                                  self.families, stages[0],
                                                  max(self.target / 2, self.target - np.nan_to_num(self.step.errors).max()), self.memory_limit,
                                                  self.windows and self.windows.problems, only_the_end=self.times is None,
                                                  largest_unless_settling=self.largest_unless_settling, most_updates=most_updates)
            final = self.windows and self.windows_for_the_time_step(self.windows.sizes, self.sites_for_the_time_step())
            settled = final is None or (measured_on is not None and final <= measured_on)
            if not settled:
                measured_on, halvings = final, self.step.halvings
                self.step = self.time_step(final, max(1, halvings))
                settled = self.step.halvings == halvings
            if not settled:
                self.windows = None              # the evolution is another one
            elif len(stages) == 1:
                break
            else:
                stages.pop(0)
        if self.windows is None and self.on_windows_only:
            raise ValueError(f"no window of up to {self.largest_window} qubits within memory_limit holds every term of the observable together "
                             "with the qubits that are coupled to it most strongly; equally strong ones join a window together")
