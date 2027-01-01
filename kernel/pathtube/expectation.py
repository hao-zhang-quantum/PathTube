"""Expectation values: what to compute, and how.

An ExpectationValue holds the initial state, the evolution and the observable, which together form a closed contour in time. Nothing is
computed when it is written down. compute() returns the value at the end of the evolution, time_series() the values on the way.
"""
import warnings
import weakref
from copy import copy
from dataclasses import dataclass, field
from numbers import Integral
from operator import index

import numpy as np

from . import compiler, path_tube
from .evolution import Evolution
from .flips import flipped_evolution, flipped_operator, flipped_state
from .memory import larger_limit, parse_memory
from .operators import Operator, ProductState
from .result import LinkedClusterResult, WindowedPathTubeResult
from .simulation import MOST_ENTRIES_OF_A_STRING
from .solver import METHODS, Solver
from .worldlines import Worldlines

DEFAULT_TARGET_ERROR = 0.01
BYTES_PER_CONFIGURATION = 24             # 8 for the configuration, 16 for the amplitude
WORK_SPACE = 32                          # work space of one step, in units of the above


def expectation(observable, initial_state, evolution=None):
    """The expectation value of `observable` after `evolution` has acted on `initial_state`."""
    return ExpectationValue(observable, initial_state, evolution if evolution is not None else Evolution([]))


def otoc(circuit, butterfly_operator, measured_operator, initial_state, order=1):
    """The out-of-time-order correlator <(B(t) M)^(2 order)> of the butterfly operator B and the measured operator M, for an initial state
    that is an eigenstate of M with eigenvalue 1.

    It is the expectation value of M after an echo: the circuit, B, and the inverse circuit. For order 2 the echo runs twice with M in
    between, and so on. For other initial states the expectation value after the echo is returned."""
    if order < 1:
        raise ValueError("the order of an OTOC is at least 1")
    echo = circuit.then(butterfly_operator).then(circuit.adjoint())
    evolution = echo
    for _ in range(order - 1):
        evolution = evolution.then(measured_operator).then(echo)
    return expectation(measured_operator, initial_state, evolution)


class ExpectationValue:
    def __init__(self, observable, initial_state, evolution):
        if not isinstance(observable, Operator) or not observable.is_hermitian():
            raise ValueError("the observable must be a Hermitian operator")
        if not isinstance(initial_state, ProductState):
            raise TypeError("the initial state must be a product state, for example qubits.all_zeros()")
        if not isinstance(evolution, Evolution):
            raise TypeError("the evolution must be made by time_evolution() or be a Circuit, for example Circuit([gate, gate])")
        used = set(observable.support()).union(*(gate.qubits for gate in evolution.gates))
        if used and max(used) >= initial_state.number_of_qubits:
            raise ValueError(f"qubit {max(used)} is used, but the initial state has {initial_state.number_of_qubits} qubits")
        self.observable, self.initial_state, self.evolution = observable, initial_state, evolution
        self.flipped_qubits = frozenset()            # those on which 0 and 1 have been exchanged, see flips.py
        self.constant = observable.terms.get((), 0.0).real
        self.series = None                           # what time_series() returned last
        self._numbers = self._whole_result = None    # of the last result, and a weak reference to the result itself

    @property
    def result(self):
        """What compute() returned last, or None. The problem keeps the numbers, and not the states of the calculation, which can take gigabytes.
        If the result itself is not in use any more, its derivative() and path_tube() repeat the calculation first. Then the states are there until
        the next compute()."""
        whole = self._whole_result and self._whole_result()
        return self._numbers if whole is None else whole

    def without_results(self):
        problem = copy(self)
        problem.series = problem._numbers = problem._whole_result = None
        return problem

    def __getstate__(self):
        return {**self.__dict__, "_whole_result": None}                # a weak reference cannot be copied to another process

    def save(self, file, states=False):
        """Write the problem to a file, for example "magnet.json", together with `result` and `series` if they have been computed.
        pathtube.load_problem() reads it again. With `states`, the states of the last calculation are stored as well, so that derivative() and
        path_tube() do not repeat it after loading. The file is then an archive with arrays, and can take gigabytes. The problem itself does not keep
        the states, so the result should still be in a variable; otherwise the calculation is repeated before saving. A time-dependent Hamiltonian
        is a Python function and cannot be saved."""
        from .saving import save_problem                             # which needs this class
        save_problem(self, file, states)

    # ---- simplification -------------------------------------------------------------------------------------------------------------

    def reduced(self, on_the_way=False, perturbed=()):
        """The same problem on the qubits that matter, and {qubit: its number there}. Gates that meet their inverse are cancelled, unless
        values on the way are wanted as well. For `perturbed`, see compiler.keep_causal_cone."""
        gates = self.evolution.gates if on_the_way else compiler.cancel_inverse_pairs(self.evolution.gates)
        gates = compiler.keep_causal_cone(gates, self.observable, perturbed)
        number = {qubit: index for index, qubit in enumerate(sorted(set(self.observable.support()).union(*(gate.qubits for gate in gates))))}
        observable = Operator({tuple((number[qubit], letter) for qubit, letter in string): coefficient
                               for string, coefficient in self.observable.terms.items()})
        state = ProductState([self.initial_state.single_qubit_states[qubit] for qubit in number])
        return ExpectationValue(observable, state, Evolution([gate.relabelled(number) for gate in gates], self.evolution.duration)), number

    def orders_for_a_derivative(self, changing):
        """The problems whose derivatives are averaged; `changing` is from derivatives.commuting_terms_that_change."""
        if not changing:
            return [self]
        other = self.with_diagonal_gates_reversed()
        pairs = zip(self.evolution.gates, other.evolution.gates)
        return [self] if all(gate.matrix is after.matrix and gate.qubits == after.qubits for gate, after in pairs) else [self, other]

    def with_diagonal_gates_reversed(self):
        """The same problem, with the diagonal gates of every time step in the opposite order."""
        return self.with_evolution(Evolution(compiler.reversed_diagonal_gates(self.evolution.gates), self.evolution.duration))

    def simulation_plan(self, qubits_per_group=4, perturbed=()):
        """What a path-tube calculation would simulate, after removing everything that cannot influence the observable."""
        after_cancellation = compiler.cancel_inverse_pairs(self.evolution.gates)
        gates = compiler.keep_causal_cone(after_cancellation, self.observable, perturbed)
        groups, steps = self.steps(gates, qubits_per_group, after_cancellation)
        return SimulationPlan(self.initial_state.number_of_qubits, len(self.evolution), len(gates), groups, steps, self.observable)

    def steps(self, gates, qubits_per_group, coupling_gates):
        """The groups of qubits, chosen from the couplings in `coupling_gates`, and the steps made of `gates`."""
        if not 1 <= qubits_per_group <= 5:
            raise ValueError("qubits_per_group is between 1 and 5")
        active = set(self.observable.support()).union(*(gate.qubits for gate in gates))
        groups = compiler.group_qubits([gate for gate in coupling_gates if active.issuperset(gate.qubits)], sorted(active), qubits_per_group)
        group_of_qubit = {qubit: index for index, group in enumerate(groups) for qubit in group}
        return groups, compiler.collect_steps(gates, group_of_qubit)

    def worldlines(self):
        """The worldlines of this expectation value: how quantum states move through the circuit, and in which order the averaging engine
        considers them. See worldlines.Worldlines."""
        return Worldlines(self)

    # ---- calculation ----------------------------------------------------------------------------------------------------------------

    def compute(self, target_error=None, max_configurations=None, memory_limit=None, method="auto", largest_window=None, selection="path_tube",
                qubits_per_group=4, kept_worldlines=None, random_draws=None):
        """The expectation value at the end of the evolution. It is returned, and is also available as `result`.

        target_error        the calculation grows until the estimated error is below this (default 0.01)
        memory_limit        for example "24GB"; the calculation does not grow beyond it. The list of gates, about 0.6 GB for a
                            million of them, comes on top. By default 4 GB, or half of the memory of a machine with less than 8 GB
        method              "state_vector"     exact, with all configurations of the qubits that matter
                            "linked_clusters"  exact calculations on growing windows around the observable, for time evolutions
                            "windowed_path_tube"  the same, together with one larger window that is solved by a path tube; for later times
                            "path_tube"        only the configurations that matter, in moving frames
                            "averaging"        some worldlines exactly, random signs in place of the others; for circuits that scramble
                            "auto"             small calculations first, then larger ones, and for circuits the averaging engine, until one
                                               of them reaches the target; if none does, the one with the smallest estimated error
        largest_window      number of qubits in the largest windows. By default 25, or up to 30 where they are cheap enough

        For the path tube:
        max_configurations  configurations kept at every step. On its own it fixes the calculation, which then runs with a sixteenth, with a
                            quarter and with all of them; together with target_error, and in a window, it is the upper limit. A few hundred
                            are needed for a reliable estimate of the error
        selection           "path_tube" keeps what matters for the state and for the observable, "amplitude" for the state only
        qubits_per_group    qubits that share a moving frame; larger groups absorb more entanglement and cost more per configuration

        For the averaging engine:
        kept_worldlines     how many worldlines are kept, or a list of the qubits in which they start (see worldlines()). On its own it fixes the
                            calculation; together with target_error it is the upper limit. By default as many as fit into memory_limit. More are
                            possible if the circuit falls into a few pieces that fit: then configurations are selected at random between the
                            pieces, on average at most max_configurations of them, in two independent copies
        random_draws        how often the signs are drawn. By default as often as the target asks for, up to 256 times
        """
        if selection not in ("path_tube", "amplitude"):
            raise ValueError('selection is "path_tube" or "amplitude"')
        kept_worldlines = worldlines_to_keep(kept_worldlines, self.initial_state.number_of_qubits)
        target, memory = self._settings(target_error, max_configurations, memory_limit, method, kept_worldlines, random_draws)[1:]
        arguments = dict(target_error=target_error, max_configurations=max_configurations, memory_limit=memory, method=method,
                         largest_window=largest_window, selection=selection, qubits_per_group=qubits_per_group, kept_worldlines=kept_worldlines,
                         random_draws=random_draws)
        if self._numbers is not None:
            self._numbers = self._numbers.without_states()               # those of the calculation before may have been needed again
        problem = self.without_results()                                 # so that no result refers to the problem that refers to it
        result = problem.solve(**arguments)
        self._numbers, self._whole_result = result.without_states(_repeated=(problem, arguments)), weakref.ref(result)
        if result.converged is False:
            size_was_chosen = any(size is not None for size in (max_configurations, kept_worldlines, random_draws))
            advice = "" if size_was_chosen else what_may_help(result, memory)
            warnings.warn(f"the target {target:.2g} was not reached: {result}{advice}", stacklevel=2)
        return result

    def solve(self, target_error, max_configurations, memory_limit, method, largest_window, selection, qubits_per_group, kept_worldlines,
              random_draws):
        """compute() without checks, and without a trace in the problem."""
        method, target, memory = self._settings(target_error, max_configurations, memory_limit, method, kept_worldlines, random_draws)
        return Solver(self, method, target, memory, largest_window, max_configurations, qubits_per_group, selection, kept_worldlines,
                      random_draws).result()

    def time_series(self, target_error=None, max_configurations=None, memory_limit=None, method="auto", largest_window=None, qubits_per_group=4):
        """The expectation value at the end of every time step, all from one calculation. It is also available as `series`. The arguments are those
        of compute(). The path tube is used only if there is no other way, and keeps the largest amplitudes, because there is no single final time
        to look back from; for the times that matter most, compute() is more accurate."""
        if method in ("averaging", "windowed_path_tube"):
            raise ValueError(f"{method} gives the value at the end of an evolution only; use compute()")
        method, target, memory = self._settings(target_error, max_configurations, memory_limit, method)
        self.series = series = Solver(self, method, target, memory, largest_window, max_configurations, qubits_per_group).time_series()
        if series.converged is not None and not series.converged.all():
            first = series.times[~series.converged][0]
            warnings.warn(f"the target {target:.2g} was not reached for all times; the first one is {first:.4g}", stacklevel=2)
        return series

    @staticmethod
    def _settings(target_error, max_configurations, memory_limit, method, kept_worldlines=None, random_draws=None):
        if method not in METHODS:
            raise ValueError(f"method is one of {', '.join(METHODS)}")
        if kept_worldlines is not None or random_draws is not None:
            if method not in ("auto", "averaging"):
                raise ValueError(f"kept_worldlines and random_draws belong to the averaging engine, and have no meaning for {method}")
            if random_draws is not None and not (isinstance(random_draws, Integral) and random_draws >= 2):
                raise ValueError("random_draws is an integer of at least 2")
            method = "averaging"
        if method == "averaging" and max_configurations is not None and not max_configurations >= 4:
            raise ValueError("max_configurations must be at least 4")
        if method == "averaging":
            if target_error is None and kept_worldlines is None:
                target_error = DEFAULT_TARGET_ERROR
            max_configurations = None
        if max_configurations is not None:
            if not max_configurations >= 4:
                raise ValueError("max_configurations must be at least 4")
            if method not in ("auto", "windowed_path_tube", "path_tube"):
                raise ValueError(f"max_configurations limits the path tube, and has no meaning for {method}")
            method = "path_tube" if method == "auto" else method
        if target_error is None and method != "averaging" and (max_configurations is None or method == "windowed_path_tube"):
            target_error = DEFAULT_TARGET_ERROR
        if target_error is not None and not target_error > 0:
            raise ValueError("target_error must be positive")
        return method, target_error, parse_memory(memory_limit)

    def with_evolution(self, evolution):
        problem = ExpectationValue(self.observable, self.initial_state, evolution)
        problem.flipped_qubits = self.flipped_qubits
        return problem

    def with_flips(self, qubits):
        """The same value, with 0 and 1 exchanged on some qubits. Doing it twice gives the problem back."""
        if not qubits:
            return self
        problem = ExpectationValue(flipped_operator(self.observable, qubits), flipped_state(self.initial_state, qubits),
                                   flipped_evolution(self.evolution, qubits))
        problem.flipped_qubits = self.flipped_qubits ^ qubits
        return problem


def what_may_help(result, memory):
    """More configurations in a large window, or more memory, unless the time step is to blame or the machine has no more."""
    larger = larger_limit(memory)
    if not result.time_step_error < result.truncation_error + result.window_error:
        return ""
    if isinstance(result, WindowedPathTubeResult):
        return f'. method="windowed_path_tube" with max_configurations={4 * result.max_configurations} may help.'
    if larger is None:
        return ""
    windows = " and a larger largest_window" if isinstance(result, LinkedClusterResult) else ""
    return f'. A larger memory_limit, for example "{larger}",{windows} may help.'


def worldlines_to_keep(chosen, number_of_qubits):
    """A number, or a list of qubits."""
    if chosen is None:
        return None
    try:
        kept = index(chosen)
    except TypeError:
        try:
            kept = [index(qubit) for qubit in chosen]
        except TypeError:
            raise ValueError("kept_worldlines is a number, or a list of the qubits in which the worldlines start") from None
    if not kept or (np.ndim(kept) == 0 and kept < 1):
        raise ValueError("at least one worldline has to be kept")
    unknown = [qubit for qubit in kept if not 0 <= qubit < number_of_qubits] if isinstance(kept, list) else []
    if unknown:
        raise ValueError(f"kept_worldlines contains {unknown}, but the qubits are 0 to {number_of_qubits - 1}")
    return kept


@dataclass
class SimulationPlan:
    number_of_qubits: int
    gates_given: int
    gates_needed: int
    groups: list
    steps: list = field(repr=False)
    observable: Operator = field(repr=False)

    @property
    def active_qubits(self):
        return sum(len(group) for group in self.groups)

    @property
    def entangling_steps(self):
        return sum(len(step.groups) == 2 for step in self.steps)

    @property
    def steps_per_part(self):
        """For a path tube that keeps only the backward states between parts of the evolution, and those within one part."""
        return max(1, int(np.ceil(np.sqrt(len(self.steps)))))

    def bytes_per_configuration(self, only_value=False):
        """Memory per kept configuration: the forward and the backward states of all steps, also of the previous run with a quarter of the
        configurations, and the work space of one step or of the observable, whichever is larger. If only the value is needed, it is enough to keep
        the backward states of a few steps."""
        group_of_qubit = {qubit: index for index, group in enumerate(self.groups) for qubit in group}
        entries = 1
        for string in self.observable.terms:
            groups = {group_of_qubit[qubit] for qubit, _ in string}
            entries = max(entries, min(MOST_ENTRIES_OF_A_STRING, 2 ** sum(len(self.groups[group]) for group in groups)))
        states = 1.25 * (1 + path_tube.BACKWARD_RATIO) * (self.entangling_steps + 1)
        if only_value:
            states = min(states, path_tube.BACKWARD_RATIO * (2 * self.steps_per_part + 1) + 2)
        return BYTES_PER_CONFIGURATION * (states + max(WORK_SPACE, 8 * entries))

    def bytes_of_matrices(self):
        """Memory for the matrices of the steps: those between the moving bases, and those of the gates, of which equal ones are kept once."""
        different = {tuple((gate.matrix.tobytes(), gate.qubits) for gate in step.gates): step for step in self.steps}
        return sum(16 * 4 ** sum(len(self.groups[group]) for group in step.groups) for steps in (self.steps, different.values()) for step in steps)

    def fits(self, configurations, memory_limit):
        """Whether the states of all steps can be kept."""
        return self.bytes_of_matrices() + configurations * self.bytes_per_configuration() <= memory_limit

    def number_that_fits(self, memory_limit, only_value=False):
        """Of configurations; none if there is not even enough memory for the matrices."""
        return max(0, int((memory_limit - self.bytes_of_matrices()) // self.bytes_per_configuration(only_value)))

    def largest_number_of_configurations(self, wanted, memory_limit, only_value=False):
        possible = self.number_that_fits(memory_limit, only_value)
        if wanted is not None and possible < wanted:
            warnings.warn(f"{max(4, possible)} configurations instead of {wanted} fit into memory_limit", stacklevel=3)
        return max(4, int(min(wanted or np.inf, possible)))

    def __str__(self):
        return (f"{self.number_of_qubits} qubits, of which {self.active_qubits} influence the observable\n"
                f"{self.gates_given} gates, of which {self.gates_needed} remain after cancellation and the causal cone\n"
                f"{len(self.groups)} groups of up to {max((len(g) for g in self.groups), default=0)} qubits, {self.entangling_steps} "
                f"entangling steps\nup to {self.bytes_per_configuration() * 1e6 / 1e9:.2g} GB per million configurations")
