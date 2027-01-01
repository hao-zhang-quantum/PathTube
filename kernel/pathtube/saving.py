"""Problems in files: ExpectationValue.save() and load_problem().

The file is text in the JSON format. It says how the problem was written down: a time evolution is stored as its Hamiltonian, its duration and the
time step, and `automatic` says that compute() may choose another one. Evolutions that were joined or inverted refer to their parts by number, and a
part that occurs twice, as in an echo, is stored once. Circuits are stored gate by gate, and equal matrices once. The last result is stored with its
numbers and with the arguments of compute(). If somebody has changed the problem in the file, the result does not belong to it any more and is left
out. The states of its calculation are added if they are asked for (saved_states.py).

Every gate has an origin, a number by which an echo recognizes the inverse of a gate (see evolution.Gate). The numbers start anew in every
session. So the file has small numbers in their place, a block and an index in this block, and the same ones stay equal.
"""
import hashlib
import json
import math
import re
import warnings
from dataclasses import fields
from pathlib import Path

import numpy as np

from . import saved_states
from .evolution import BITS_OF_AN_INDEX, Circuit, Evolution, Gate, Generator, is_unitary, new_origins, time_evolution
from .expectation import ExpectationValue
from .operators import Operator, ProductState
from .result import AveragingResult, LinkedClusterResult, PathTubeResult, StateVectorResult, TimeSeries, WindowedPathTubeResult
from .saved_states import read_value, written_value

KINDS = {kind._method: kind for kind in (StateVectorResult, LinkedClusterResult, WindowedPathTubeResult, PathTubeResult, AveragingResult)}
ARGUMENTS = ExpectationValue.solve.__code__.co_varnames[1:ExpectationValue.solve.__code__.co_argcount]                      # without self
FORMAT, VERSION = "PathTube problem", 1


# ---- numbers, matrices and operators --------------------------------------------------------------------------------------------------

def written_number(number):
    """A real number as it is, and a complex one as [real part, imaginary part]. Python writes as many digits as it takes to read the same number."""
    number = complex(number)
    return [number.real, number.imag] if number.imag else number.real


def read_number(written):
    return complex(*written) if isinstance(written, list) else complex(written)


def written_array(array):
    return [written_array(row) for row in array] if np.ndim(array) > 1 else [written_number(number) for number in array]


def read_array(written, dimensions):
    """An array with 1 or 2 dimensions. A complex number is a list as well, so the number of dimensions has to be known."""
    return np.array([read_array(row, 1) for row in written] if dimensions == 2 else [read_number(number) for number in written], dtype=complex)


def written_operator(operator):
    """For example {"Z0 Z1": -1.0, "X0": -0.5}, the identity being the empty string."""
    written = {" ".join(f"{letter}{int(qubit)}" for qubit, letter in string): written_number(c) for string, c in operator.terms.items()}
    if len(read_operator(written).terms) < len(operator.terms):             # reading also refuses strings that were made by hand and are not in order
        raise ValueError("an operator contains the same Pauli string twice")
    return written


def read_operator(written):
    terms = {}
    for text, coefficient in written.items():
        factors = [re.fullmatch(r"([XYZ])(0|[1-9]\d*)", factor) for factor in text.split()]
        if not all(factors):
            raise ValueError(f"{text!r} is not a Pauli string such as 'Z0 Z1'")
        string = tuple((int(factor[2]), factor[1]) for factor in factors)
        if any(first >= second for (first, _), (second, _) in zip(string, string[1:])):
            raise ValueError(f"the qubits in {text!r} do not increase")
        terms[string] = read_number(coefficient)
    return Operator(terms)


# ---- evolutions -----------------------------------------------------------------------------------------------------------------------

def with_all_parts(description):
    """The Evolution.description and those of everything it was made from, every part before the ones that need it. Without recursion, for long
    chains."""
    ordered, seen, waiting = [], set(), [(description, False)]
    while waiting:
        current, parts_are_done = waiting.pop()
        if parts_are_done:
            ordered.append(current)
        elif id(current) not in seen:
            seen.add(id(current))
            waiting.append((current, True))
            if isinstance(current, tuple):
                waiting.extend((part, False) for part in reversed(current) if isinstance(part, (tuple, Evolution)))
    return ordered


class Writer:
    def __init__(self, evolution):
        self.blocks, self.evolutions, self.number_of = {}, [], {}
        for part in with_all_parts(evolution.description):
            self.number_of[id(part)] = len(self.evolutions)
            self.evolutions.append(self.by_gates(part) if isinstance(part, Evolution) else self.by_steps(*part))

    def block(self, origin):
        return self.blocks.setdefault(abs(origin) >> BITS_OF_AN_INDEX, len(self.blocks))

    def by_steps(self, kind, *details):
        if kind == "time-dependent":
            raise ValueError("a problem with a time-dependent Hamiltonian cannot be saved, because the Hamiltonian is a Python function; "
                             "keep the program that writes it down")
        if kind == "time_evolution":
            hamiltonian, duration, time_step, automatic, order, first_origin = details
            return {"kind": kind, "hamiltonian": written_operator(hamiltonian), "duration": duration, "time_step": time_step,
                    "automatic": automatic, "order": order, "origins": self.block(first_origin)}
        if kind == "with_time_steps":
            return {"kind": kind, "of": self.number_of[id(details[0])], "factor": float(details[1])}
        return {"kind": kind, "of": [self.number_of[id(part)] for part in details]}                                  # "then" or "adjoint"

    def by_gates(self, evolution):
        matrices, number_of_matrix, known, chosen = [], {}, {}, []
        for gate in evolution.gates:
            objects = id(gate.matrix), id(gate.generator)
            if objects not in known:
                contents = gate.matrix.tobytes(), gate.generator and (gate.generator.hamiltonian.tobytes(), gate.generator.duration)
                if contents not in number_of_matrix:
                    number_of_matrix[contents] = len(matrices)
                    matrices.append({"matrix": written_array(gate.matrix)})
                    if gate.generator:
                        matrices[-1].update(hamiltonian=written_array(gate.generator.hamiltonian), duration=float(gate.generator.duration))
                known[objects] = number_of_matrix[contents]
            chosen.append(known[objects])
        origins, mask = [gate.origin for gate in evolution.gates], (1 << BITS_OF_AN_INDEX) - 1
        in_order = bool(origins) and origins[0] > 0 and not origins[0] & mask and all(
            origin == origins[0] + index for index, origin in enumerate(origins))
        written = {"kind": "gates", "duration": float(evolution.duration), "matrices": matrices,
                   "gates": [[list(gate.qubits), number] for gate, number in zip(evolution.gates, chosen)],
                   "times": [float(gate.time) for gate in evolution.gates],
                   "instantaneous": [index for index, gate in enumerate(evolution.gates) if gate.instantaneous],
                   "origins": self.block(origins[0]) if in_order else
                   [[self.block(origin), abs(origin) & mask, 1 if origin > 0 else -1] for origin in origins]}
        if isinstance(evolution, Circuit):
            written.update(kind="circuit", number_of_qubits=int(evolution.number_of_qubits))
        return written


def checked(number, size=None, least=0):
    """A whole number that is not too small or too large for the place where it is used."""
    if type(number) is not int or number < least or (size is not None and number >= size):
        raise ValueError(f"{number!r} is not a whole number from {least}" + (f" to {size - 1}" if size is not None else ""))
    return number


class Reader:
    def __init__(self, written):
        self.first_origins, self.evolutions = {}, []
        for part in written:
            read = {"time_evolution": self.by_steps, "gates": self.by_gates, "circuit": self.by_gates}.get(part["kind"], self.from_parts)
            self.evolutions.append(read(part))

    def first_origin(self, block):
        if checked(block) not in self.first_origins:
            self.first_origins[block] = new_origins()
        return self.first_origins[block]

    def by_steps(self, part):
        if not isinstance(part["automatic"], bool):
            raise ValueError("`automatic` is true or false")
        return time_evolution(read_operator(part["hamiltonian"]), part["duration"], part["time_step"], part["order"],
                              _first_origin=self.first_origin(part["origins"]), _automatic=part["automatic"])

    def from_parts(self, part):
        if part["kind"] == "with_time_steps":
            return self.evolutions[checked(part["of"], len(self.evolutions))].with_time_steps(part["factor"])
        first, *others = [self.evolutions[checked(number, len(self.evolutions))] for number in part["of"]]
        if part["kind"] == "then":
            return first.then(*others)
        if part["kind"] == "adjoint":
            return first.adjoint()
        raise ValueError(f"an evolution of the kind {part['kind']!r} is not known")

    def by_gates(self, part):
        made = [(read_array(entry["matrix"], 2),
                 Generator(read_array(entry["hamiltonian"], 2), entry["duration"]) if "hamiltonian" in entry else None) for entry in part["matrices"]]
        origins, instantaneous, gates, known = part["origins"], set(part["instantaneous"]), [], {}
        if not all(is_unitary(matrix, 1e-9) for matrix, _ in made):            # more than for a new gate, whose adjoint can deviate a little more
            raise ValueError("the matrix of a gate must be unitary")
        if not len(part["gates"]) == len(part["times"]) == (len(origins) if isinstance(origins, list) else len(part["gates"])):
            raise ValueError("there is not one time and one origin for every gate")
        if part["duration"] < 0 or min(part["times"], default=0) < 0:
            raise ValueError("times do not start before zero")
        for index, ((qubits, number), time) in enumerate(zip(part["gates"], part["times"])):
            key = tuple(qubits), number
            if key not in known:
                matrix, generator = made[checked(number, len(made))]
                known[key] = Gate(np.eye(len(matrix)), [checked(qubit) for qubit in qubits]).changed(matrix=matrix, generator=generator)
            if isinstance(origins, list):
                block, place, sign = origins[index]
                origin = (1 if sign > 0 else -1) * (self.first_origin(block) + checked(place))
            else:
                origin = self.first_origin(origins) + index
            gates.append(known[key].changed(time=time, instantaneous=index in instantaneous, origin=origin))
        return Circuit(gates, part["number_of_qubits"]) if part["kind"] == "circuit" else Evolution(gates, part["duration"])


# ---- results --------------------------------------------------------------------------------------------------------------------------

def public_fields(kind):
    return [field.name for field in fields(kind) if not field.name.startswith("_")]


def written_result(result):
    given = {name: value for name, value in result._repeated[1].items() if value is not None}
    numbers = {name: getattr(result, name) for name in public_fields(type(result))}
    return written_value({**numbers, "settings": {**result.settings, "method": result._method}, "arguments": given})


def checked_numbers(values):
    """None of them may be missing, or a word."""
    if not all(type(value) in (int, float) for value in values):
        raise ValueError("a value or an error is not a number")
    return values


def read_result(written, problem):
    written = read_value(written)
    kind, arguments = KINDS[written["settings"]["method"]], written["arguments"]
    result = object.__new__(kind)
    for name in public_fields(kind):
        setattr(result, name, written[name])
    checked_numbers([result.value, result.estimated_error, result.truncation_error, result.window_error, result.time_step_error,
                     result.elapsed_seconds])
    result.convergence = [(size, *checked_numbers((value, error))) for size, value, error in written["convergence"]]
    result._settings = written["settings"]
    result._repeated = problem, {name: arguments.pop(name, None) for name in ARGUMENTS}
    if arguments:
        raise KeyError(*arguments)
    return result


def read_series(written):
    values = {name: read_value(written[name]) for name in public_fields(TimeSeries)}
    for name in ("times", "values", "estimated_errors"):
        values[name] = np.array(checked_numbers(values[name]), dtype=float)
    values["converged"] = None if values["converged"] is None else np.array(values["converged"], dtype=bool)
    if len({len(values[name]) for name in ("times", "values", "estimated_errors", "converged") if values[name] is not None}) != 1:
        raise ValueError("there is not one value for every time")
    return TimeSeries(**values)


# ---- problems -------------------------------------------------------------------------------------------------------------------------

def save_problem(problem, file, states=False):
    """Nothing is written if the problem cannot be saved."""
    from . import __version__
    given = problem.with_flips(problem.flipped_qubits)                  # with the states 0 and 1 in the names of the user
    contents = {"format": FORMAT, "version": VERSION, "pathtube": __version__, "observable": written_operator(given.observable),
                "initial_state": written_array(given.initial_state.single_qubit_states), "evolutions": Writer(given.evolution).evolutions}
    if problem._numbers is not None or problem.series is not None:
        contents["computed_for"] = fingerprint_of_problem(contents)
    if problem._numbers is not None:
        contents["result"] = written_result(problem._numbers)
    if problem.series is not None:
        contents["series"] = written_value({name: getattr(problem.series, name) for name in public_fields(TimeSeries)})
    if states:
        if problem.result is None:
            raise ValueError("compute() has not been called, so there are no states that could be saved")
        contents["states"], arrays = saved_states.states_of(problem.result, problem)

        def text_with(checksums):
            contents["states"]["checksums"] = checksums
            contents["fingerprint_of_states"] = fingerprint(contents["states"])
            return json.dumps(contents, allow_nan=False)
        saved_states.write_archive(file, text_with, arrays)
    else:
        Path(file).write_text(json.dumps(contents, allow_nan=False) + "\n", encoding="utf-8")


def without_repetitions(pairs):
    """Python would keep the last of several entries with the same name."""
    entries = dict(pairs)
    if len(entries) < len(pairs):
        raise ValueError("a name occurs twice in the same place")
    return entries


def finite_number(text):
    """Also called for NaN and Infinity, which Python reads although they do not belong to JSON."""
    if not math.isfinite(float(text)):
        raise ValueError(f"{text} is not a finite number")
    return float(text)


def fingerprint(contents):
    """Other programs may write 1 instead of 1.0, and the names in another order."""
    def with_equal_numbers(written):
        if isinstance(written, dict):
            return {name: with_equal_numbers(entry) for name, entry in written.items()}
        if isinstance(written, list):
            return [with_equal_numbers(entry) for entry in written]
        return float(written) if type(written) is int else written
    return hashlib.sha256(json.dumps(with_equal_numbers(contents), sort_keys=True).encode("utf-8")).hexdigest()[:16]


def fingerprint_of_problem(contents):
    return fingerprint([contents["observable"], contents["initial_state"], contents["evolutions"]])


def load_problem(file):
    """The problem that problem.save(file) has written. Only numbers and names are read from the file, and no code is run."""
    from . import __version__
    try:
        text = saved_states.text_in(file) if saved_states.is_archive(file) else Path(file).read_text(encoding="utf-8")
        contents = json.loads(text, object_pairs_hook=without_repetitions, parse_constant=finite_number,
                              parse_float=finite_number)
    except (ValueError, RecursionError) as error:                 # also if it is not text at all
        raise ValueError(f"{file} is not a problem that was saved with PathTube: {error}") from None
    if not isinstance(contents, dict) or contents.get("format") != FORMAT:
        raise ValueError(f"{file} is not a problem that was saved with PathTube")
    if checked(contents.get("version"), least=1) > VERSION:
        raise ValueError(f"{file} was saved with a newer version of PathTube")
    try:
        state = ProductState([read_array(amplitudes, 1) for amplitudes in contents["initial_state"]])
        problem = ExpectationValue(read_operator(contents["observable"]), state, Reader(contents["evolutions"]).evolutions[-1])
        if ("result" in contents or "series" in contents) and contents["computed_for"] != fingerprint_of_problem(contents):
            warnings.warn(f"the problem in {file} was changed after it had been solved, so its results are left out", stacklevel=2)
            return problem
        if "result" in contents:
            problem._numbers = read_result(contents["result"], problem.without_results())
            if "states" in contents and contents["pathtube"] == __version__:
                if contents["fingerprint_of_states"] == fingerprint(contents["states"]):
                    problem._numbers._stored = saved_states.StoredStates(file, text, contents["states"])
                else:
                    warnings.warn(f"the states in {file} were changed and are left out", stacklevel=2)
        if "series" in contents:
            problem.series = read_series(contents["series"])
        return problem
    except ValueError as error:
        raise ValueError(f"{file} is damaged: {error}") from error
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError, RecursionError, NotImplementedError) as error:
        raise ValueError(f"{file} is damaged: {type(error).__name__} {error}") from error
