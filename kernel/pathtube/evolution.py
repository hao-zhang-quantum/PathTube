"""Evolutions: circuits and the time evolution under a Hamiltonian are the same kind of object, a sequence of gates."""
import itertools
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from .drive import Drive
from .operators import Operator, as_operator


BITS_OF_AN_INDEX = 40                       # an origin is the number of a block and, in the last bits, an index in this block
blocks_of_origins = itertools.count(1)


@dataclass(frozen=True)
class Generator:
    """What a gate exp(-i duration hamiltonian) was made from; needed for derivatives of the expectation value. A term that is added to the
    Hamiltonian does not change a gate that `is_a_field`, the mean field of qubits that are left out."""
    hamiltonian: np.ndarray
    duration: float
    is_a_field: bool = False


def is_unitary(matrix, tolerance):
    return np.abs(matrix.conj().T @ matrix - np.eye(len(matrix))).max() <= tolerance                  # not for a matrix with NaN


class Gate:
    """A unitary matrix on one or two qubits, the first qubit being the most significant. `time` is the time at which the gate ends. The
    `generator` is known for gates that come from a Hamiltonian. An `instantaneous` gate takes no time, like an operator that is inserted into
    an evolution. `origin` is a number that a gate gets when it becomes part of an evolution. Its adjoint has the negative number, so that an
    echo can be recognized."""
    __slots__ = ("matrix", "qubits", "time", "generator", "instantaneous", "origin")          # a long evolution has millions of gates

    def __init__(self, matrix, qubits, time=0.0, generator=None, instantaneous=False):
        matrix, qubits = np.asarray(matrix, dtype=complex), tuple(int(qubit) for qubit in qubits)
        dimension = 2 ** len(qubits)
        if len(qubits) not in (1, 2) or len(set(qubits)) != len(qubits):
            raise ValueError("a gate acts on one qubit or on two different qubits")
        if min(qubits) < 0:
            raise ValueError(f"qubits are numbered from 0, so there is no qubit {min(qubits)}")
        if matrix.shape != (dimension, dimension):
            raise ValueError(f"a gate on {len(qubits)} qubit(s) needs a {dimension} x {dimension} matrix")
        if not is_unitary(matrix, 1e-10):
            raise ValueError("the matrix of a gate must be unitary")
        self.matrix, self.qubits, self.time, self.generator, self.instantaneous = matrix, qubits, time, generator, instantaneous
        self.origin = 0

    def __repr__(self):
        return f"Gate(qubits={self.qubits}, time={self.time}, matrix={self.matrix.tolist()})"

    def adjoint(self):
        return self.changed(matrix=self.matrix.conj().T, origin=-self.origin,
                            generator=self.generator and replace(self.generator, duration=-self.generator.duration))

    def changed(self, **attributes):
        """A copy with other qubits, another time or the like. The matrix has been checked before, and is not checked again."""
        copy = object.__new__(Gate)
        copy.matrix, copy.qubits, copy.time, copy.generator, copy.instantaneous, copy.origin = (
            self.matrix, self.qubits, self.time, self.generator, self.instantaneous, self.origin)
        for name, value in attributes.items():
            setattr(copy, name, value)
        return copy

    def relabelled(self, number):
        """The gate on the qubits number[qubit]. This is changed(qubits=...), but faster, because it is done for every gate in every window."""
        copy = object.__new__(Gate)
        copy.matrix, copy.time, copy.generator, copy.instantaneous, copy.origin = (
            self.matrix, self.time, self.generator, self.instantaneous, self.origin)
        copy.qubits = tuple([number[qubit] for qubit in self.qubits])
        return copy


@dataclass(frozen=True)
class Splitting:
    """How an evolution was split into time steps, `time_step` being the longest one. `rescaled(factor)` is the same evolution with time steps that
    are longer by the factor; `automatic` says that the time step was not chosen by the user. `coarseness_at` has for every qubit the time step in
    units of the couplings: multiplied by the sum of all coefficients in the Hamiltonian that belong to the qubit. `fewest_steps` is the smallest
    number of time steps in any of the parts that were joined, apart from those without an error. `made_by` is the name of the function or method that
    made the evolution, followed by its arguments, see Evolution.description. `follows_a_drive` if the Hamiltonian depends on time."""
    order: int
    time_step: float
    automatic: bool
    rescaled: Callable
    coarseness_at: dict
    fewest_steps: float
    made_by: tuple
    follows_a_drive: bool = False

    @property
    def coarseness(self):
        return max(self.coarseness_at.values(), default=0.0)

    def every_part_has_fewer_steps(self, factor):
        """With time steps that are longer by the factor than with half of them. A part that is a single time step would keep its error."""
        return self.fewest_steps > factor / 2


class Evolution:
    """A sequence of gates, applied from first to last. `duration` is the physical time it takes; circuits count one unit per gate layer."""

    def __init__(self, gates, duration=None, splitting=None):
        self.gates, self.splitting = with_origins(gates), splitting
        if any(following.time < gate.time for gate, following in zip(self.gates, self.gates[1:])):
            raise ValueError("the times of the gates must not decrease; to join two evolutions, use first.then(second)")
        last = self.gates[-1].time if self.gates else 0.0
        self.duration = last if duration is None else duration
        if self.duration < last - self.time_tolerance:
            raise ValueError(f"the last gate ends at time {last}, after the end of the evolution at {self.duration}")

    @property
    def time_tolerance(self):
        """Times that differ by less are equal up to rounding."""
        return 1e-9 * abs(self.duration)

    @property
    def time_step(self):
        """The time step of the Trotter formula, the longest one if they differ, and None for a circuit. compute() can choose another one, which
        is in the settings of the result."""
        return self.splitting.time_step if self.splitting else None

    @property
    def description(self):
        """What has to be known to make the evolution again. This is the evolution itself if it is a list of gates. Otherwise it is a tuple with
        a name and arguments, in which the evolutions it was made from are represented by their descriptions, so that no gates are kept."""
        return self.splitting.made_by if self.splitting else self

    def then(self, following):
        """This evolution followed by another one, by a gate, or by an operator that is a single Pauli string, such as a butterfly operator.
        A gate and an operator act in no time."""
        if isinstance(following, Operator):
            following = Evolution(pauli_string_gates(following), duration=0.0)
        if isinstance(following, Gate):
            following = Evolution([following.changed(time=0.0, instantaneous=True)], duration=0.0)
        if not isinstance(following, Evolution):
            raise TypeError(f"an evolution can be followed by an evolution, a gate or an operator, not by a {type(following).__name__}")
        shifted = [gate.changed(time=gate.time + self.duration) for gate in following.gates]
        parts, splitting = [part.splitting for part in (self, following) if part.splitting], None
        if parts:
            splitting = Splitting(min(part.order for part in parts), max(part.time_step for part in parts), all(part.automatic for part in parts),
                                  lambda factor: self.with_time_steps(factor).then(following.with_time_steps(factor)),
                                  largest_of_each(part.coarseness_at for part in parts), min(part.fewest_steps for part in parts),
                                  ("then", self.description, following.description), any(part.follows_a_drive for part in parts))
        return Evolution(self.gates + tuple(shifted), self.duration + following.duration, splitting)

    def with_time_steps(self, factor):
        """The same evolution with time steps that are longer by the factor. A circuit has no time steps and stays as it is."""
        if self.splitting is None or factor == 1:
            return self
        longer = self.splitting.rescaled(factor)
        longer.splitting = replace(longer.splitting, made_by=("with_time_steps", self.description, factor))
        return longer

    def adjoint(self):
        """The inverse evolution: the adjoint gates in reverse order."""
        start_times = {}
        ends = sorted({gate.time for gate in self.gates})
        for previous, end in zip([0.0] + ends, ends):
            start_times[end] = previous
        inverse, reversed_gates = {}, []                       # equal gates keep sharing one matrix
        for gate in reversed(self.gates):
            key = id(gate.matrix), id(gate.generator)
            if key not in inverse:
                inverse[key] = gate.adjoint()
            reversed_gates.append(inverse[key].changed(qubits=gate.qubits, instantaneous=gate.instantaneous, origin=-gate.origin,
                                                       time=self.duration - (gate.time if gate.instantaneous else start_times[gate.time])))
        splitting = self.splitting and replace(self.splitting, rescaled=lambda factor: self.with_time_steps(factor).adjoint(),
                                               made_by=("adjoint", self.description))
        return Evolution(reversed_gates, self.duration, splitting)

    def __len__(self):
        return len(self.gates)


class Circuit(Evolution):
    """A quantum circuit from a list of gates (see pathtube.gates). Gates on different qubits share a layer; layer n ends at time n.
    `number_of_qubits` is the smallest number that has room for all gates, unless it is given."""

    def __init__(self, gates, number_of_qubits=None):
        layer_of_qubit, timed, gates = {}, [], list(gates)
        self.number_of_qubits = number_of_qubits or 1 + max((qubit for gate in gates for qubit in gate.qubits), default=0)
        for gate in gates:
            layer = 1 + max(layer_of_qubit.get(qubit, 0) for qubit in gate.qubits)
            layer_of_qubit.update({qubit: layer for qubit in gate.qubits})
            timed.append(gate.changed(time=float(layer)))
        super().__init__(sorted(timed, key=lambda gate: gate.time))

    @classmethod
    def from_openqasm(cls, text):
        """The circuit in a text in the language OpenQASM, version 2 or 3. Other packages can write such a text, for example Qiskit with
        qiskit.qasm2.dumps(circuit) and Cirq with circuit.to_qasm(). Measurements at the end are left out."""
        from .openqasm import gates_from_openqasm                        # which needs the gates of this module
        return cls(*gates_from_openqasm(text))


def new_origins():
    """The first of 2^40 numbers that no other evolution uses."""
    return next(blocks_of_origins) << BITS_OF_AN_INDEX


def with_origins(gates):
    """The gates, each with a number of its own unless it has one from an earlier evolution."""
    gates = tuple(gates)
    if all(gate.origin for gate in gates):
        return gates
    first = new_origins()
    return tuple(gate if gate.origin else gate.changed(origin=first + index) for index, gate in enumerate(gates))


def pauli_string_gates(operator):
    if len(operator.terms) != 1 or abs(abs(next(iter(operator.terms.values()))) - 1) > 1e-12:
        raise ValueError("only a single Pauli string can be inserted into an evolution, because it has to be unitary")
    return [Gate(Operator({((qubit, letter),): 1}).matrix(), (qubit,), instantaneous=True) for qubit, letter in next(iter(operator.terms))]


def split_by_support(hamiltonian):
    """{qubits: Operator}, all terms that act on the same one or two qubits collected together."""
    parts = {}
    for string, coefficient in hamiltonian.terms.items():
        qubits = tuple(qubit for qubit, _ in string)
        if len(qubits) > 2:
            raise NotImplementedError("Hamiltonian terms on more than two qubits are not supported in this version")
        if qubits:
            parts[qubits] = parts.get(qubits, Operator()) + Operator({string: coefficient})
    return parts


def layers_of(parts):
    """Distribute the supports of the terms over layers whose members commute. `parts` are dictionaries {qubits: Operator}, one for each time.

    Terms that contain only Pauli Z form the last layer. Of the others, the single-qubit terms form the first layer. Pairs whose numbers differ by
    the same amount form chains, in which every pair begins where the one before ends, and the pairs of a chain belong to two layers in turn. On a
    lattice the layers then repeat after two sites, and most of its windows pose the same problem."""
    diagonal = {qubits: True for part in parts for qubits in part}
    for part in {id(part): part for part in parts}.values():
        for qubits, operator in part.items():
            diagonal[qubits] = diagonal[qubits] and all(letter == "Z" for string in operator.terms for _, letter in string)
    layers, place = {}, {}
    for qubits in sorted(diagonal, key=lambda qubits: (len(qubits), qubits)):
        distance = qubits[-1] - qubits[0]
        if not diagonal[qubits] and distance:
            place[qubits] = 1 - place.get((qubits[0] - distance, qubits[0]), 1)
        layers.setdefault((1, 0, 0) if diagonal[qubits] else (0, distance, place.get(qubits, 0)), []).append(qubits)
    return [layers[key] for key in sorted(layers)]


def exponential(hermitian, duration):
    energies, vectors = np.linalg.eigh(hermitian)
    return (vectors * np.exp(-1j * duration * energies)) @ vectors.conj().T


def time_evolution(hamiltonian, duration, time_step=None, order=2, *, _first_origin=None, _automatic=False):
    """The evolution exp(-i H t) for a time `duration` (hbar = 1), split into gates by a Trotter formula of second or fourth order.

    hamiltonian  an Operator with terms on one or two qubits, or a function that returns one for a given time
    duration     a negative duration evolves backwards in time
    time_step    without it, the time step is chosen when an expectation value is computed, to suit the target error. It has to be given for
                 a time-dependent Hamiltonian, which is averaged over every step, and should be short enough to follow its changes: a pulse
                 shorter than a quarter of a step can be missed. Steps in which the Hamiltonian jumps are divided there. The splitting error falls as
                 time_step^order and is part of the estimated error
    """
    time_dependent, automatic = callable(hamiltonian) or isinstance(hamiltonian, Drive), time_step is None or _automatic
    duration, time_step = float(duration), None if time_step is None else float(time_step)
    if order not in (2, 4):
        raise ValueError("the order of the Trotter formula is 2 or 4")
    if not np.isfinite(duration):
        raise ValueError("the duration must be a finite number")
    if time_step is None:
        if time_dependent:
            raise ValueError("a time-dependent Hamiltonian needs a time_step, short enough to follow its changes")
        time_step = 0.05 / max((abs(c) for string, c in as_operator(hamiltonian).terms.items() if string), default=1.0)
    if not time_step > 0:
        raise ValueError("time_step must be positive")
    drive, divisions = None, 1
    if time_dependent:
        drive = hamiltonian = hamiltonian if isinstance(hamiltonian, Drive) else Drive(hamiltonian, duration, time_step)
        if time_step < (1 - 1e-9) * drive.time_step:
            # What lies between two jumps can be shorter than the new step. So the parts of the first steps are divided, and not the duration.
            divisions, time_step = int(np.ceil(drive.time_step / time_step - 1e-9)), drive.time_step
    number_of_steps = max(1, int(np.ceil(abs(duration) / time_step - 1e-9)))
    step, direction = abs(duration) / number_of_steps, -1 if duration < 0 else 1
    suzuki = 1 / (4 - 4 ** (1 / 3))
    fractions = [1.0] if order == 2 else [suzuki, suzuki, 1 - 4 * suzuki, suzuki, suzuki]
    starts = np.cumsum([0.0] + fractions[:-1])

    def parts_of(operator):
        if not operator.is_hermitian():
            raise ValueError("the Hamiltonian must be Hermitian")
        return split_by_support(operator)

    ends = [(index + 1) * step for index in range(number_of_steps - 1)] + [abs(duration)]    # without a rounding error at the end
    if time_dependent:
        factors = [(time, fraction * length, parts_of(drive.average(first + start * length, first + (start + fraction) * length)))
                   for begin, end in zip([0.0] + ends, ends) for time, first, length in drive.smooth_pieces(begin, end, divisions)
                   for start, fraction in zip(starts, fractions)]
    else:
        constant = parts_of(as_operator(hamiltonian))
        factors = [(end, fraction * step, constant) for end in ends for fraction in fractions]
    # A term that is zero for a while still gets its gates, so that the derivative with respect to it is complete.
    layers = layers_of([parts for _, _, parts in factors])
    sweep = [(layer, 0.5) for layer in layers[:-1]] + [(layer, 1.0) for layer in layers[-1:]] + [(layer, 0.5) for layer in reversed(layers[:-1])]
    first_origin = _first_origin or new_origins()              # shared by all time steps, so that a refined echo is still an echo
    gates, known = [], {}
    for end, length, parts in factors:
        for layer, half in sweep:
            for qubits in layer:
                key = (qubits, length, half)
                if time_dependent or key not in known:
                    matrix, gate_duration = parts.get(qubits, Operator()).matrix(qubits), direction * half * length
                    known[key] = Gate(exponential(matrix, gate_duration), qubits, 0.0, Generator(matrix, gate_duration))
                gates.append(known[key].changed(time=end, origin=first_origin + len(gates)))

    def rescaled(factor):
        longer = time_evolution(hamiltonian, duration, factor * (step or time_step) / divisions, order, _first_origin=first_origin)
        return Evolution(longer.gates, longer.duration, replace(longer.splitting, automatic=automatic))

    different = {(id(parts), length): parts for _, length, parts in factors}
    coarseness = largest_of_each({qubit: length * couplings for qubit, couplings in sum_of_couplings(parts).items()}
                                 for (_, length), parts in different.items())
    if len(layers) == 1 or have_one_letter_per_qubit(different.values()):                  # then all terms commute
        coarseness = {}
    fewest_steps = number_of_steps if time_dependent or any(coarseness.values()) else np.inf
    made_by = ("time-dependent",) if time_dependent else (
        "time_evolution", as_operator(hamiltonian), duration, time_step, automatic, int(order), first_origin)
    splitting = Splitting(order, step / divisions or time_step, automatic, rescaled, coarseness, fewest_steps, made_by, time_dependent)
    return Evolution(gates, abs(duration), splitting)


def largest_of_each(dictionaries):
    largest = {}
    for dictionary in dictionaries:
        for key, value in dictionary.items():
            largest[key] = max(value, largest.get(key, 0.0))
    return largest


def sum_of_couplings(parts):
    """{qubit: sum of all coefficients in the Hamiltonian that belong to it}"""
    couplings = {}
    for qubits, operator in parts.items():
        for qubit in qubits:
            couplings[qubit] = couplings.get(qubit, 0.0) + sum(map(abs, operator.terms.values()))
    return couplings


def have_one_letter_per_qubit(parts):
    letters = {}
    for operator in itertools.chain.from_iterable(part.values() for part in parts):
        for string in operator.terms:
            for qubit, letter in string:
                if letters.setdefault(qubit, letter) != letter:
                    return False
    return True
