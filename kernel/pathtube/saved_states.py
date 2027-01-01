"""The states of a calculation in a file, for problem.save(file, states=True).

The file is a zip archive. It holds the text that save() writes otherwise, as problem.json, and arrays that numpy.load() can read as well. After
load_problem(), the arrays are read when they are needed for the first time, and not at all if only the numbers of the result are wanted. What
belongs to the problem, such as the matrices of the time steps, is computed again. The arrays depend on how PathTube works inside. If another
version has written them, if somebody has changed them, or if the file is not there any more, the calculation is repeated instead.
"""
import hashlib
import math
import os
import warnings
import zipfile
import zlib
from pathlib import Path

import numpy as np

from . import linked_cluster
from .path_tube import Repetition, Run
from .result import AveragingResult, LinkedClusterResult, PathTubeResult
from .simulation import Simulation, Trajectory
from .sparse_state import SparseState

TEXT = "problem.json"
START_OF_AN_ARCHIVE = b"PK\x03\x04"
DAMAGED = zipfile.BadZipFile, zlib.error, KeyError, EOFError, RuntimeError, OSError          # what the zipfile module raises


def written_value(value):
    """Lists and dictionaries of numbers and names. Errors can be infinite or unknown, which JSON has no numbers for: "inf" and "nan"."""
    if isinstance(value, dict):
        return {name: written_value(entry) for name, entry in value.items()}
    if isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.ndim):
        return [written_value(entry) for entry in value]
    if isinstance(value, (np.generic, np.ndarray)):
        value = value.item()
    return str(value) if isinstance(value, float) and not math.isfinite(value) else value


def read_value(written):
    if isinstance(written, dict):
        return {name: read_value(entry) for name, entry in written.items()}
    if isinstance(written, list):
        return [read_value(entry) for entry in written]
    return float(written) if written in ("inf", "-inf", "nan") else written


# ---- what belongs to a result ----------------------------------------------------------------------------------------------------------

def states_of(result, problem):
    """What is written into the text, and {name: (type of the numbers, list of arrays)}. The calculation is repeated if its states are gone."""
    if isinstance(result, AveragingResult):                                         # which has no derivatives and no path tube
        return {}, {}
    expectation, arrays = result._expectation, {}
    written = {"factors": factors_between(problem.evolution, expectation.evolution), "flipped_qubits": sorted(expectation.flipped_qubits)}
    if isinstance(result, LinkedClusterResult):
        written["windows"] = written_windows(result._series)
    if isinstance(result, PathTubeResult):
        runs = [run for run in (result._run, result._previous_run) if run is not None]
        written.update(asked_for=int(result._asked_for), groups=[list(map(int, group)) for group in result._run.simulation.layout.groups],
                       runs=[written_run(run, f"run{number}/", arrays) for number, run in enumerate(runs)])
    return written, arrays


def states_from(written, arrays, problem, settings):
    """The attributes of the result, from what states_of() returned. `arrays(name)` reads an array."""
    evolution = problem.evolution
    for factor in written["factors"]:
        evolution = evolution.with_time_steps(factor)
    flipped = frozenset(written["flipped_qubits"])
    expectation = problem.with_evolution(evolution).with_flips(flipped)
    states = {"_expectation": expectation, "_memory_limit": settings["memory_limit"], "_with_other_steps": {}, "_transitions": {}}
    if "windows" in written:
        states["_series"] = read_windows(written["windows"], expectation, problem.with_flips(flipped), settings["memory_limit"])
    if "runs" in written:
        plan = expectation.simulation_plan(settings["qubits_per_group"])
        if [list(group) for group in plan.groups] != written["groups"]:
            raise ValueError("the qubits are grouped in another way")
        runs = [read_run(numbers, f"run{number}/", arrays, expectation, plan) for number, numbers in enumerate(written["runs"])]
        states.update(_run=runs[0], _previous_run=runs[1] if len(runs) > 1 else None, _asked_for=written["asked_for"],
                      _run_with=Repetition(expectation, settings["qubits_per_group"], settings["selection"]))
    return states


def factors_between(given, chosen):
    """By which the time steps of the given evolution were multiplied, one after the other."""
    factors, description = [], chosen.description
    while chosen.splitting and description is not given.description:
        kind, description, factor = description
        factors.insert(0, float(factor))
    return factors


# ---- windows ---------------------------------------------------------------------------------------------------------------------------

NUMBERS_OF_WINDOWS = "window_errors", "entanglement_left", "from_the_edge", "target_error", "most_updates"


def written_windows(series):
    given = series.problems[0]
    return written_value({"sizes": series.sizes, "limits": given.families.limits, "times": given.times, "histories": series.histories,
                          **{name: getattr(series, name) for name in NUMBERS_OF_WINDOWS}})


def read_windows(written, expectation, problem, memory_limit):
    written = read_value(written)
    families = linked_cluster.window_families(problem, *written["limits"], is_known_to_fit=True)
    numbers = {name: np.array(written[name]) if isinstance(written[name], list) else written[name] for name in NUMBERS_OF_WINDOWS}
    problems = linked_cluster.both_problems(expectation, np.array(written["times"]), families, memory_limit)
    histories = tuple([np.array(values) for values in history] for history in written["histories"])
    for windows, history in zip(problems, histories):
        windows.values.update(zip(written["sizes"], history))                 # so that they are not computed again
    comparison = linked_cluster.Comparison(expectation, families, written["sizes"])
    return linked_cluster.WindowSeries(histories[0][-1], histories=histories, comparison=comparison, problems=problems, **numbers)


# ---- path tubes ------------------------------------------------------------------------------------------------------------------------

def written_run(run, folder, arrays):
    """The states in both directions, one after the other, and the frames after every step."""
    for direction, states in (("forward", run.forward.states), ("backward", run.backward)):
        different = list({id(state): state for state in states}.values())                     # a step that only moves a frame keeps the state
        number_of = {id(state): number for number, state in enumerate(different)}
        arrays[folder + direction + "_states"] = np.int64, [np.array([number_of[id(state)] for state in states])]
        arrays[folder + direction + "_sizes"] = np.int64, [np.array([len(state) for state in different])]
        arrays[folder + direction + "_configurations"] = np.int64, [state.configurations for state in different]
        arrays[folder + direction + "_amplitudes"] = np.complex128, [state.amplitudes for state in different]
    arrays[folder + "frames"] = np.complex128, [frame for frames in run.simulation.frames_after_step for frame in frames]
    return {"value": float(run.value), "discarded_weight": float(run.forward.discarded_weight), "value_shift": float(run.forward.value_shift),
            "observable_error": float(run.simulation.observable_error)}


def read_run(numbers, folder, arrays, expectation, plan):
    simulation = Simulation(plan.groups, plan.steps, expectation.initial_state, expectation.observable)
    simulation.observable_error = numbers["observable_error"]
    widths, qubits = simulation.layout.widths, sum(simulation.layout.widths)
    dimensions = [[2 ** widths[group] for group in step.groups] for step in plan.steps]
    frames = iter(in_pieces(arrays(folder + "frames"), [dimension ** 2 for step in dimensions for dimension in step]))
    simulation.frames_after_step = [[next(frames).reshape(dimension, dimension) for dimension in step] for step in dimensions]
    forward, backward = (read_states(folder + direction, arrays, len(plan.steps) + 1, qubits) for direction in ("forward", "backward"))
    return Run(simulation, Trajectory(forward, numbers["discarded_weight"], numbers["value_shift"]), backward, numbers["value"])


def read_states(name, arrays, number_of_states, qubits):
    """The compiled kernel relies on configurations that are in order and not larger than possible."""
    numbers, sizes = arrays(name + "_states"), arrays(name + "_sizes")
    parts = [in_pieces(arrays(name + end), sizes) for end in ("_configurations", "_amplitudes")]
    states = [SparseState(configurations, amplitudes) for configurations, amplitudes in zip(*parts)]
    for state in states:
        if len(state) and (state.configurations[0] < 0 or state.configurations[-1] >> qubits or (np.diff(state.configurations) <= 0).any()):
            raise ValueError("the configurations are not in order")
    if len(numbers) != number_of_states or not len(states) or min(numbers) < 0 or max(numbers) >= len(states):
        raise ValueError("there is not one state for every step")
    return [states[number] for number in numbers]


def in_pieces(array, sizes):
    if min(sizes, default=0) < 0 or sum(map(int, sizes)) != len(array):
        raise ValueError("an array does not have the expected size")
    return np.split(array, np.cumsum(sizes)[:-1]) if len(sizes) else []


# ---- the file --------------------------------------------------------------------------------------------------------------------------

def write_archive(file, text_with, arrays):
    """Under another name at first, because the file can be the one from which the states were read, and is not lost if the disk is full.
    `text_with(checksums)` is the text; the archive computes a checksum of every array while it is written."""
    file = Path(file).resolve()                                                     # not in the place of a link
    unfinished = file.with_name(f"{file.name}.{os.getpid()}.unfinished")
    try:
        with zipfile.ZipFile(unfinished, "w") as archive:
            for name, (kind, pieces) in arrays.items():
                with archive.open(name + ".npy", "w", force_zip64=True) as entry:
                    shape = (sum(piece.size for piece in pieces),)
                    np.lib.format.write_array_header_1_0(entry, {"descr": np.dtype(kind).str, "fortran_order": False, "shape": shape})
                    for piece in pieces:
                        entry.write(np.ascontiguousarray(piece, dtype=kind).tobytes())
            archive.writestr(TEXT, text_with({name: archive.getinfo(name + ".npy").CRC for name in arrays}))
        os.replace(unfinished, file)
    finally:
        unfinished.unlink(missing_ok=True)


def is_archive(file):
    with open(file, "rb") as opened:
        return opened.read(len(START_OF_AN_ARCHIVE)) == START_OF_AN_ARCHIVE


def text_in(file):
    """Raises a ValueError if the archive is damaged."""
    try:
        with zipfile.ZipFile(file) as archive:
            return archive.read(TEXT).decode("utf-8")
    except DAMAGED as error:
        raise ValueError(f"the archive is damaged: {error}") from None


class StoredStates:
    """The states of a result in a file, which are read when they are needed."""

    def __init__(self, file, text, written):
        self.file, self.written, self.text = Path(file).resolve(), written, hashlib.sha256(text.encode("utf-8")).digest()

    def read(self, problem, settings):
        """None if they cannot be read."""
        try:
            if hashlib.sha256(text_in(self.file).encode("utf-8")).digest() != self.text:
                raise ValueError("the file has changed")
            with zipfile.ZipFile(self.file) as archive:
                def read_array(name):
                    if archive.getinfo(name + ".npy").CRC != self.written["checksums"][name]:
                        raise ValueError("an array was changed")
                    with archive.open(name + ".npy") as entry:
                        return np.lib.format.read_array(entry, allow_pickle=False)
                return states_from(self.written, read_array, problem, settings)
        except (*DAMAGED, ValueError, IndexError, TypeError, StopIteration) as error:
            warnings.warn(f"the states in {self.file} cannot be used ({error}), so the calculation is repeated", stacklevel=4)
            return None
