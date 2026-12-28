"""What a calculation returns: the value with its estimated error, derivatives, the path tube, and time series."""
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import state_vector
from .compiler import keep_causal_cone
from .derivatives import diagonal_terms_that_change
from .evolution import split_by_support
from .operators import Operator
from .path_tube import FEWEST_FOR_A_DERIVATIVE, enlarged

SAFETY_OF_A_DERIVATIVE = 3        # multiplies the changes from which the error of a derivative is estimated, found with random problems


def matrices_of_perturbation(perturbation, evolution):
    """{qubits: matrix} of an operator that is added to the Hamiltonian. The Hamiltonian must have terms on the same qubits."""
    if not isinstance(perturbation, Operator) or not perturbation.is_hermitian():
        raise ValueError("the derivative is taken with respect to the strength of a Hermitian operator")
    parts = split_by_support(perturbation)
    generated = {tuple(sorted(gate.qubits)) for gate in evolution.gates if gate.generator is not None}
    missing = [qubits for qubits in parts if qubits not in generated]
    if missing:
        raise ValueError(f"the evolution has no Hamiltonian term on the qubits {missing[0]}; derivatives are available for operators "
                         "that act on the same qubits as the terms of the Hamiltonian")
    return {qubits: part.matrix(qubits) for qubits, part in parts.items()}


@dataclass
class Result:
    """value              the expectation value
    estimated_error    the sum of the three errors below; an estimate, not a bound
    converged          whether target_error was reached (None if no target was set)
    truncation_error   from the configurations that were left out, or from the worldlines that were replaced and the random draws
    window_error       from the correlations that do not fit into the windows
    time_step_error    from splitting the evolution into time steps; nan if it could not be measured
    convergence        [(size of the calculation, value, error), ...], the last one being the result"""
    value: float
    estimated_error: float
    converged: bool
    truncation_error: float
    window_error: float
    time_step_error: float
    convergence: list = field(repr=False)
    elapsed_seconds: float
    _expectation: object = field(repr=False)
    _memory_limit: float = field(repr=False)

    def parts_of_the_error(self):
        return {"truncation": self.truncation_error, "windows": self.window_error, "time step": self.time_step_error}

    def __str__(self):
        def text(error):
            return f"{error:.1g}" if np.isfinite(error) else "unknown"

        parts = [f"{name} {text(error)}" for name, error in self.parts_of_the_error().items() if not error == 0]
        return (f"{self.value:.6f}, estimated error {text(self.estimated_error)}" + (f" ({', '.join(parts)})" if parts else "")
                + f"; {self.method()}, {self.elapsed_seconds:.1f} s")

    def path_tube(self, time):
        raise ValueError('this value was computed without discarding anything; use compute(method="path_tube") to see its path tube')

    def derivative(self, with_respect_to):
        """d<O>/d(strength) when `strength * with_respect_to` is added to the Hamiltonian of the evolution, in all of its parts that have
        terms on the same qubits. For the derivative with respect to a coupling, pass the operator that it multiplies. Returns a Derivative
        with its own estimated error, because derivatives converge more slowly than the value."""
        return self._derivative(with_respect_to, matrices_of_perturbation(with_respect_to, self._expectation.evolution))


@dataclass
class StateVectorResult(Result):
    """The exact value, apart from the time step."""
    number_of_amplitudes: int
    _transitions: dict = field(default_factory=dict, repr=False)       # what all derivatives have in common

    def method(self):
        return f"complete state vector with {self.number_of_amplitudes} amplitudes"

    def _derivative(self, perturbation, matrices):
        changing, values = diagonal_terms_that_change(matrices, self._expectation.evolution.gates), []
        keep_all = state_vector.needs_all_amplitudes(self._expectation.observable, perturbation)
        for order, expectation in enumerate(self._expectation.orders_for_a_derivative(changing)):
            problem, number = expectation.reduced(perturbed=changing)          # what can be left out depends on the order
            inside = {tuple(number[qubit] for qubit in qubits): matrix for qubits, matrix in matrices.items()
                      if all(qubit in number for qubit in qubits)}
            key = order, frozenset(changing), keep_all
            if inside and key not in self._transitions:
                solver = state_vector.StateVector(problem, keep_all, memory_limit=self._memory_limit)
                self._transitions[key] = solver.transitions(problem.observable)
            values.append(state_vector.derivative_from(self._transitions[key], inside) if inside else 0.0)
        return Derivative(float(np.mean(values)), 0.0)


@dataclass
class LinkedClusterResult(Result):
    """The value from exact calculations on windows around the observable. `window_size` is the number of qubits in the largest ones. The
    window error comes from the changes while the windows grow; it is infinite if there are too few sizes to compare."""
    window_size: int
    _series: object = field(repr=False)

    def method(self):
        return f"exact windows of up to {self.window_size} qubits"

    def _derivative(self, perturbation, matrices):
        gates = self._expectation.evolution.gates
        gates = keep_causal_cone(gates, self._expectation.observable, diagonal_terms_that_change(matrices, gates))
        cone = {tuple(sorted(gate.qubits)) for gate in gates}
        if not cone & set(matrices):
            return Derivative(0.0, 0.0)
        value, error = self._series.derivative(perturbation, self._memory_limit)
        if error == np.inf:
            warnings.warn("the windows are too small for the derivative, and its error is unknown; compute the value with a larger largest_window, "
                          'or with method="path_tube"', stacklevel=3)
        return Derivative(value, error)


@dataclass
class PathTubeResult(Result):
    """The value from a limited number of configurations. The truncation error is the larger of what the backward amplitudes give for all
    omissions together and the change of the value since the previous run, which kept a quarter of the configurations. If more than a
    hundredth of the state was discarded, the estimate of the previous run is added, and the sum is divided by the share of the state that is
    left. It is infinite if hardly anything is left.

    max_configurations  configurations kept at every step
    discarded_weight    sum over all steps of the discarded part of the state"""
    max_configurations: int
    discarded_weight: float
    _run: object = field(repr=False)
    _previous_run: object = field(repr=False)
    _run_with: object = field(repr=False)          # run_with(configurations) repeats the calculation with another number of them
    _asked_for: int = field(repr=False)            # configurations; the value may have become exact with fewer, while a derivative does not

    def method(self):
        return f"path tube of {self.max_configurations} configurations"

    def path_tube(self, time):
        """The configurations that carry the expectation value on the latest time slice that is not after `time`. Slices lie between two
        steps of the simulation, and a step can cover several layers of gates: the attribute `time` of the path tube says where it is."""
        ends = [step.time for step in self._run.simulation.steps]
        index = next((i for i, end in enumerate(ends) if end > time + self._expectation.evolution.time_tolerance), len(ends))
        return PathTube(self._run.forward.states[index], self._run.backward[index], self._run.simulation.layout, max(ends[:index], default=0.0))

    def _derivative(self, perturbation, matrices):
        changing = diagonal_terms_that_change(matrices, self._expectation.evolution.gates)

        def runs_with(share, known=None):
            if changing:                       # the gates that matter are others, and there are two orders of them
                return [self._run_with(max(1, self._asked_for // share), changing, reverse) for reverse in (False, True)]
            return [known or self._run_with(max(1, self.max_configurations // share))]

        many = max(self._asked_for, FEWEST_FOR_A_DERIVATIVE)
        last = runs_with(1, self._run)
        values, exact = zip(*(run.derivative(matrices, many) for run in last))
        value = float(np.mean(values))
        if all(exact):
            return Derivative(value, 0.0)
        # The change of the state is carried forward, or the observable back: the two leave out different configurations.
        difference = abs(value - np.mean([run.derivative_from_backward_states(matrices) for run in last]))
        quarter, sixteenth = (np.mean([run.derivative(matrices, many // share)[0] for run in runs_with(share, known)])
                              for share, known in ((4, self._previous_run), (16, None)))
        difference += abs(value - quarter) + abs(quarter - sixteenth) / 2          # one change alone can be small by accident
        discarded_weight = max(run.forward.discarded_weight for run in last)
        return Derivative(value, float(enlarged(SAFETY_OF_A_DERIVATIVE * difference, discarded_weight)))

    @property
    def value_shift(self):
        """The change of the value caused by the omitted configurations, to first order and with its sign."""
        return self._run.value_shift


@dataclass
class AveragingResult(Result):
    """The average over random signs that take the place of some worldlines. The truncation error has two parts. One is from the worldlines that
    were replaced: the change of the value since fewer were kept, the influence of the others when they were tried one by one, in pairs and many
    at once, and the difference between signs with and without a bias. The other one, `statistical_error`, is twice the standard error of the
    average.

    kept_worldlines    the qubits in which the kept worldlines start. For an observable with several terms, those of the term with the most
    random_draws       number of draws of the signs"""
    kept_worldlines: list
    statistical_error: float
    random_draws: int

    def parts_of_the_error(self):
        return {"worldlines": self.truncation_error - self.statistical_error, "draws": self.statistical_error, "time step": self.time_step_error}

    def method(self):
        return f"{len(self.kept_worldlines)} worldlines kept, average over {self.random_draws} random draw{'s' * (self.random_draws != 1)}"

    def path_tube(self, time):
        raise ValueError('the averaging engine follows worldlines and has no path tube; use compute(method="path_tube")')

    def derivative(self, with_respect_to):
        raise ValueError("the averaging engine has no derivatives; use another method")


@dataclass
class Derivative:
    """The estimated error comes from the changes while the calculation grew, and is infinite if they cannot tell it. The error of the time
    step is not in it."""
    value: float
    estimated_error: float


class PathTube:
    """One time slice of the path tube, at `time`. `contributions` are Re(backward* forward), largest first; they add up to the
    expectation value, apart from what was discarded and from a constant in the observable.
    `configurations[i]` lists the label of every group in its moving frame, label 0 being the most probable basis state."""

    def __init__(self, forward, backward, layout, time):
        backward_amplitudes = backward.amplitudes_at(forward.configurations)
        contributions = np.real(backward_amplitudes.conj() * forward.amplitudes)
        order = np.argsort(-np.abs(contributions), kind="stable")
        self.groups, self.time = layout.groups, time
        self.contributions = contributions[order]
        self.forward_amplitudes, self.backward_amplitudes = forward.amplitudes[order], backward_amplitudes[order]
        labels = [layout.labels(forward.configurations[order], (g,)) for g in range(len(self.groups))]
        self.configurations = np.stack(labels, axis=1) if labels else np.zeros((len(forward), 0), dtype=np.int64)

    def width(self, tolerance):
        """The smallest number of configurations, taken in order of |contribution|, that reproduces the sum within the tolerance for good."""
        remaining = np.abs(np.cumsum(self.contributions[::-1])[::-1])
        outside = np.nonzero(remaining >= tolerance)[0]
        return int(outside[-1] + 1) if outside.size else 0


@dataclass
class TimeSeries:
    """times, values, estimated_errors    one entry for every time step, starting with time 0
    converged                            for every time, whether target_error was reached (None if no target was set)
    method                               how the values were computed"""
    times: np.ndarray
    values: np.ndarray
    estimated_errors: np.ndarray
    converged: np.ndarray
    method: str
    elapsed_seconds: float
