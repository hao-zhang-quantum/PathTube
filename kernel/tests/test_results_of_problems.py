"""The last result belongs to the problem: problem.result, also after saving and loading. The states of the calculation do not."""
import gc
import json
import pickle
import weakref

import numpy as np
import pytest

import pathtube as pt
from pathtube.saving import KINDS, public_fields, read_result, written_result

QUBITS = pt.Qubits(pt.SquareLattice(3, 3))
X, Z = QUBITS.pauli_x, QUBITS.pauli_z
MAGNET = -sum(Z[i] * Z[j] for i, j in QUBITS.lattice.bonds) - 1.0 * sum(X)
CALCULATIONS = {
    "state vector": dict(target_error=1e-3),
    "windows": dict(method="linked_clusters", target_error=0.05),
    "large window": dict(method="windowed_path_tube", target_error=0.05, max_configurations=256),
    "path tube": dict(method="path_tube", max_configurations=64),
    "path tube with a target": dict(method="path_tube", target_error=0.02),
    "small largest window": dict(method="linked_clusters", largest_window=np.int64(4)),
}


def magnet():
    return pt.expectation(Z[4], QUBITS.all_zeros(), pt.time_evolution(MAGNET, 0.4))


def scrambling():
    random, gates = np.random.default_rng(5), []
    for layer in range(5):
        gates += [pt.gates.rotation(letter, qubit, random.uniform(0, 3)) for qubit in range(9) for letter in "XZ"]
        gates += [pt.gates.iswap(qubit, qubit + 1) for qubit in range(layer % 2, 8, 2)]
    return pt.otoc(pt.Circuit(gates), X[0], Z[4], QUBITS.all_zeros())


def numbers(result):
    public = {name: value for name, value in vars(result).items() if not name.startswith("_")}
    return json.dumps({**public, "settings": result.settings, "text": str(result)}, default=float)


def saved_and_loaded(problem, folder):
    problem.save(folder / "problem.json")
    return pt.load_problem(folder / "problem.json")


def test_the_result_is_the_one_that_was_returned():
    problem = magnet()
    assert problem.result is None and problem.series is None
    first = problem.compute(target_error=0.01)
    assert problem.result is first
    second = problem.compute(method="path_tube", max_configurations=16)
    assert problem.result is second and first.value != second.value
    series = problem.time_series(target_error=0.01)
    assert problem.series is series and problem.result is second


@pytest.mark.filterwarnings("ignore:the target")
@pytest.mark.parametrize("name", CALCULATIONS)
def test_the_problem_keeps_the_numbers_and_not_the_states(name, tmp_path):
    problem = magnet()
    result = problem.compute(**CALCULATIONS[name])
    before, kind, states = numbers(result), type(result), weakref.ref(result)
    slope = result.derivative(sum(X))
    loaded = saved_and_loaded(problem, tmp_path)
    del result
    assert states() is None                                     # at once, without a search for cycles
    for later in (problem.result, loaded.result):
        assert type(later) is kind and numbers(later) == before and "_expectation" not in vars(later)
        again = later.derivative(sum(X))                        # repeats the calculation
        assert (again.value, again.estimated_error) == pytest.approx((slope.value, slope.estimated_error), abs=1e-10)
        assert numbers(later) == before and "_expectation" in vars(later)
        if kind.__name__ == "PathTubeResult":
            assert later.path_tube(0.2).contributions.sum() == pytest.approx(later.value, abs=0.1)
    assert saved_and_loaded(loaded, tmp_path).result.settings == problem.result.settings


@pytest.mark.parametrize("method", KINDS)
def test_every_kind_of_result_can_be_written(method):
    """With numbers that are made up, of the types that the engines return."""
    made_up = dict(value=np.float64(0.1) + 0.2, estimated_error=np.inf, converged=np.bool_(False), window_error=np.nan,
                   number_of_amplitudes=np.int64(7),
                   convergence=[(np.int64(4), 0.1, np.inf), (5, np.float64(1 / 3), 1e-300)], kept_worldlines=[np.int64(3), 1])
    result = object.__new__(KINDS[method])
    for name in public_fields(KINDS[method]):
        setattr(result, name, made_up.get(name, 3))
    result._settings = {"method": method, "time_step": None, "memory_limit": 4e9}
    result._repeated = None, {"target_error": 0.1, "largest_window": None}
    read = read_result(json.loads(json.dumps(written_result(result), allow_nan=False)), None)
    assert type(read) is KINDS[method] and read.settings == result.settings
    assert {name: repr(made_up.get(name, 3)) for name in public_fields(KINDS[method]) if name not in made_up} == {
        name: repr(getattr(read, name)) for name in public_fields(KINDS[method]) if name not in made_up}
    assert read.value == 0.1 + 0.2 and read.estimated_error == np.inf and read.converged is False and np.isnan(read.window_error)
    assert read.convergence == [(4, 0.1, np.inf), (5, 1 / 3, 1e-300)] and read._repeated[1]["target_error"] == 0.1


def test_the_averaging_engine(tmp_path):
    problem = scrambling()
    before = numbers(problem.compute(kept_worldlines=3, random_draws=8))
    assert numbers(problem.result) == before == numbers(saved_and_loaded(problem, tmp_path).result)
    with pytest.raises(ValueError, match="no derivatives"):
        problem.result.derivative(sum(X))


def test_a_program_that_looks_for_methods_starts_no_calculation():
    """As notebooks do before they show an object."""
    problem = magnet()
    problem.compute(target_error=0.01)
    assert not hasattr(problem.result, "_repr_html_") and not hasattr(problem.result, "__deepcopy__")
    assert "_expectation" not in vars(problem.result)


def test_states_that_were_needed_again_stay_until_the_next_calculation():
    problem = magnet()
    problem.compute(method="path_tube", max_configurations=64)
    problem.result.path_tube(0.2)
    assert "_run" in vars(problem.result)                                   # without a variable of the user
    run = weakref.ref(problem.result._run)
    problem.compute(target_error=0.01)
    assert run() is None
    problem.compute(method="path_tube", max_configurations=64)
    of_the_user = problem.result
    of_the_user.path_tube(0.2)
    problem.compute(target_error=0.01)
    assert "_run" in vars(of_the_user)


def test_settings_can_be_changed_for_another_purpose(tmp_path):
    problem = magnet()
    result = problem.compute(target_error=0.01)
    for owner in (result, problem.result, saved_and_loaded(problem, tmp_path).result):
        before, settings = owner.settings, owner.settings
        settings.pop("time_step")
        settings["method"] = "path_tube"
        assert owner.settings == before
    assert saved_and_loaded(problem, tmp_path).result.settings == result.settings


def test_a_repetition_that_chooses_another_method(monkeypatch):
    """As a later version may do."""
    problem, solve, methods = magnet(), pt.ExpectationValue.solve, []
    problem.compute(target_error=0.02)
    slope = problem.result.derivative(sum(X)).value

    def other_choice(self, method, **arguments):
        methods.append(method)
        return solve(self, method="linked_clusters" if method == "auto" else method, **arguments)

    problem.compute(target_error=0.02)
    monkeypatch.setattr(pt.ExpectationValue, "solve", other_choice)
    assert problem.result.derivative(sum(X)).value == pytest.approx(slope, abs=1e-10) and methods == ["auto", "state_vector"]


def test_infinite_arguments(tmp_path):
    problem = magnet()
    slope = problem.compute(memory_limit=np.inf, target_error=0.01).derivative(sum(X)).value
    assert saved_and_loaded(problem, tmp_path).result.derivative(sum(X)).value == pytest.approx(slope, abs=1e-10)


def test_a_problem_that_was_changed_in_the_file_has_no_result(tmp_path):
    problem, file = magnet(), tmp_path / "problem.json"
    problem.compute(target_error=0.01)
    problem.time_series(target_error=0.01)
    problem.save(file)
    contents = json.loads(file.read_text())
    file.write_text(json.dumps(contents, indent=2, sort_keys=True).replace("-1.0", "-1"))                  # as another program may write it
    assert pt.load_problem(file).result.value == problem.result.value
    contents["evolutions"][0]["hamiltonian"]["X4"] = -0.5
    file.write_text(json.dumps(contents))
    with pytest.warns(UserWarning, match="results are left out"):
        changed = pt.load_problem(file)
    assert changed.result is None and changed.series is None


def test_a_calculation_that_fails_leaves_the_result_before():
    problem = magnet()
    value = problem.compute(target_error=0.01).value
    with pytest.raises(ValueError):
        problem.compute(method="state_vector", memory_limit="1K")
    assert problem.result.value == value


def test_series_in_a_file(tmp_path):
    problem = magnet()
    series, loaded = problem.time_series(target_error=0.01), saved_and_loaded(problem, tmp_path)
    assert loaded.result is None
    for name in ("times", "values", "estimated_errors", "converged"):
        before, after = getattr(series, name), getattr(loaded.series, name)
        assert np.array_equal(before, after) and before.dtype == after.dtype
    assert str(loaded.series) == str(series) and loaded.series.settings == series.settings
    problem.time_series(method="path_tube", max_configurations=32)
    assert saved_and_loaded(problem, tmp_path).series.converged is None


def test_errors_that_are_infinite_or_unknown(tmp_path):
    problem = magnet()
    problem.compute(target_error=0.01)
    problem._numbers.window_error, problem._numbers.time_step_error = np.inf, np.nan
    loaded = saved_and_loaded(problem, tmp_path)
    assert loaded.result.window_error == np.inf and np.isnan(loaded.result.time_step_error)
    json.loads((tmp_path / "problem.json").read_text(), parse_constant=pytest.fail)           # other programs do not know NaN


def test_a_damaged_result(tmp_path):
    problem, file = magnet(), tmp_path / "problem.json"
    problem.compute(target_error=0.01)
    problem.save(file)
    for old, new in (('"value"', '"valve"'), ('"estimated_error": ', '"estimated_error": null, "was": '),
                     ('"method": "state_vector"', '"method": "magic"'), ('"target_error": 0.01', '"target": 0.01')):
        text = file.read_text()
        assert old in text
        (tmp_path / "damaged.json").write_text(text.replace(old, new))
        with pytest.raises(ValueError, match="damaged"):
            pt.load_problem(tmp_path / "damaged.json")


def test_a_problem_can_still_be_sent_to_another_process():
    problem = scrambling()
    problem.compute(kept_worldlines=3, random_draws=8)
    gc.collect()
    assert pickle.loads(pickle.dumps(problem)).result.value == problem.result.value
