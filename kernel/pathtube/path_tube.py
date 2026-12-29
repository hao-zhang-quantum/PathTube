"""The path-tube calculation: a limited number of configurations, raised until the estimated error is small enough."""
from dataclasses import dataclass

import numpy as np

from . import compiler
from .simulation import Simulation

FIRST_CONFIGURATIONS = 256
SMALL_DISCARDED_WEIGHT = 0.01
NOTHING_LEFT = 5.0               # with this discarded weight, less than a hundredth of the state is left, and the value says nothing
BACKWARD_RATIO = 4               # configurations of the backward state per configuration of the forward state
FEWEST_FOR_A_DERIVATIVE = 1024   # a state can be exact with one configuration while its change needs many


@dataclass
class Run:
    simulation: Simulation
    forward: object
    backward: list
    value: float

    @property
    def value_shift(self):
        return self.forward.value_shift

    @property
    def is_exact(self):
        return self.forward.discarded_weight == 0 and self.simulation.observable_error == 0

    def derivative(self, perturbation_matrices, configurations):
        """The derivative from the change of the state, carried forward, and whether it is exact."""
        value, complete = self.simulation.derivative_forward(self.forward.states, perturbation_matrices, BACKWARD_RATIO * configurations)
        return value, complete and self.is_exact

    def derivative_from_backward_states(self, perturbation_matrices):
        return self.simulation.derivative(self.forward.states, self.backward, perturbation_matrices)


@dataclass
class Convergence:
    """The last run, the one before it, and the history [(configurations, value, truncation error), ...]."""
    run: Run
    previous_run: Run
    history: list


def ladder(limit, runs, adaptive):
    """Numbers of configurations to try, at least `runs` of them, because the changes between them are the error estimate. Every one is four
    times the one before: a smaller step at the end would make the change, and with it the estimated error, look too small."""
    numbers = [max(1, limit // 4 ** k) for k in reversed(range(runs))]
    while adaptive and numbers[0] >= 4 * FIRST_CONFIGURATIONS:
        numbers.insert(0, numbers[0] // 4)
    return numbers


def run_once(expectation, plan, configurations, selection):
    simulation = Simulation(plan.groups, plan.steps, expectation.initial_state, expectation.observable)
    first = simulation.find_frames(configurations)
    backward = simulation.carry_observable_back(first.states[-1], BACKWARD_RATIO * configurations)
    forward = simulation.follow_path_tube(backward, configurations, 1.0 if selection == "path_tube" else 0.0)
    simulation.transfer_matrices = None
    return Run(simulation, forward, backward, simulation.expectation_value(forward.states[-1], simulation.frames_at(len(plan.steps))))


def enlarged(error, discarded_weight):
    """The error if the share exp(-discarded_weight) of the state is left: the kept part can agree with itself although it is not the state."""
    return np.where(np.less(discarded_weight, NOTHING_LEFT), error * np.exp(np.minimum(discarded_weight, NOTHING_LEFT)), np.inf)


def converge(expectation, plan, target_error, limit, selection, on_windows=None, is_first_attempt=False):
    """Raise the number of configurations until the target is reached, up to the limit. Without a target there are three runs, with a sixteenth
    of the limit, a quarter and all of it. Stops early when the error falls too slowly to get below the one of `on_windows`, the value from windows
    and its error; and in a first attempt, after which others follow, also before a last run that has no chance to reach the target."""
    adaptive, history, estimates, errors, run, previous = target_error is not None, [], [], [], None, None
    numbers = ladder(limit, 3, adaptive)
    for configurations in numbers:
        previous, run = run, run_once(expectation, plan, configurations, selection)
        change = abs(run.value - history[-1][1]) if history else np.inf
        estimates.append(max(abs(run.value_shift), change) + run.simulation.observable_error)
        # Unless little of the state is discarded, the value drifts slowly as the configurations grow, and one change is too small an estimate.
        errors.append(estimates[-1] if run.forward.discarded_weight < SMALL_DISCARDED_WEIGHT else sum(estimates[-2:]))
        error = 0.0 if run.is_exact else float(enlarged(errors[-1], run.forward.discarded_weight))
        if on_windows is not None and not run.is_exact:       # windows leave out something else, so a difference is no accident
            error = max(error, abs(run.value - on_windows[0]) - on_windows[1])
        history.append((configurations, run.value, error))
        if run.is_exact or (adaptive and len(history) > 1 and error <= target_error):
            break
        # The next error will hold the last change again, unless the discarded weight becomes small. It would have to fall twice as fast for that.
        if adaptive and is_first_attempt and len(history) == len(numbers) - 1 > 1 and estimates[-1] > target_error:
            before, weight = previous.forward.discarded_weight, run.forward.discarded_weight
            if weight * min(1, weight / before if before else 1) ** 2 > SMALL_DISCARDED_WEIGHT:
                break
        if len(history) > 3 and on_windows is not None:
            best_ratio = min(errors[-2] / errors[-3], errors[-1] / errors[-2])
            if errors[-1] * best_ratio ** (len(numbers) - len(history)) > on_windows[1]:
                break
    return Convergence(run, previous, history)


def values_along_the_way(expectation, times, configurations, qubits_per_group):
    """The expectation value at every time, from one forward pass that keeps the largest amplitudes; the weight that was discarded until then; and
    the error from what was left out when very long strings were applied."""
    gates = compiler.keep_causal_cone(expectation.evolution.gates, expectation.observable)
    groups, _ = expectation.steps(gates, qubits_per_group, gates)
    group_of_qubit = {qubit: index for index, group in enumerate(groups) for qubit in group}
    steps, last_step = [], {-1: [0]}
    start = 0
    for number, time in enumerate(times):
        end = start
        while end < len(gates) and gates[end].time <= time + expectation.evolution.time_tolerance:
            end += 1
        steps += compiler.collect_steps(gates[start:end], group_of_qubit)
        last_step.setdefault(len(steps) - 1, []).append(number)
        start = end
    simulation, values = Simulation(groups, steps, expectation.initial_state, expectation.observable), np.zeros(len(times))
    discarded_weights = np.zeros(len(times))

    def measure(index, state, frames, discarded_weight):
        if index in last_step:
            values[last_step[index]] = simulation.expectation_value(state, frames)
            discarded_weights[last_step[index]] = discarded_weight

    measure(-1, simulation.initial_sparse_state(), simulation.initial_frames, 0.0)
    simulation.find_frames(configurations, measure)
    return values, discarded_weights, simulation.observable_error


def series(expectation, times, target_error, limit, qubits_per_group):
    """Values and truncation errors for all times. The error is the sum of the last three changes, each with four times the configurations, and
    it does not decrease with time."""
    changes, previous = [np.full(len(times), np.inf)] * 3, None
    for configurations in ladder(limit, 4, target_error is not None):
        values, discarded_weights, observable_error = values_along_the_way(expectation, times, configurations, qubits_per_group)
        if discarded_weights[-1] == 0 and observable_error == 0:
            return values, np.zeros(len(times)), configurations
        if previous is not None:
            changes = changes[1:] + [np.maximum.accumulate(np.abs(values - previous))]
        errors, previous = enlarged(sum(changes) + observable_error, discarded_weights), values
        if target_error is not None and errors.max() <= target_error:
            break
    return values, errors, configurations
