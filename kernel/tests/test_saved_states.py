"""problem.save(file, states=True): after loading, derivatives and path tubes do not repeat the calculation."""
import io
import json
import zipfile

import numpy as np
import pytest

import pathtube as pt
from pathtube.expectation import ExpectationValue

CHAIN, SQUARE = pt.Qubits(pt.SquareLattice(1, 14)), pt.Qubits(pt.SquareLattice(3, 4))
CALCULATIONS = {
    "state vector": (SQUARE, 0.5, dict(target_error=1e-3, method="state_vector")),
    "windows": (SQUARE, 0.4, dict(target_error=0.03, method="linked_clusters")),
    "windows on a chain": (CHAIN, 1.0, dict(target_error=1e-3, method="linked_clusters", largest_window=10)),
    "path tube": (SQUARE, 0.4, dict(method="path_tube", max_configurations=128)),
    "path tube with a target": (SQUARE, 0.4, dict(method="path_tube", target_error=0.01)),
    "exact path tube": (CHAIN, 0.2, dict(method="path_tube", max_configurations=4096, qubits_per_group=5)),
}

LARGE_WINDOW = pt.Qubits(pt.SquareLattice(6, 6)), 0.5, dict(method="windowed_path_tube", target_error=0.03, max_configurations=256)


def problem_on(qubits, duration, flip=False):
    """With `flip`, the number of ones is conserved only after an exchange of 0 and 1, and the engines use other names."""
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    center = qubits.lattice.center
    if flip:
        hamiltonian = sum(x[i] * x[j] + y[i] * y[j] + 0.5 * z[i] * z[j] for i, j in qubits.lattice.bonds) + 0.0 * x[0]
        return pt.expectation(z[center] + 0.25, qubits.neel_state(), pt.time_evolution(hamiltonian, duration)), z[center] * z[center + 1]
    hamiltonian = -sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - 1.0 * sum(x)
    return pt.expectation(z[center] + 0.25, qubits.all_zeros(), pt.time_evolution(hamiltonian, duration)), sum(x)


@pytest.fixture
def no_calculation(monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("the calculation was repeated")
    return lambda: monkeypatch.setattr(ExpectationValue, "solve", refuse)


@pytest.mark.filterwarnings("ignore:the windows", "ignore:the target", "ignore:the estimated")
@pytest.mark.parametrize("name, flip", [(name, flip) for name in CALCULATIONS for flip in (False, True)] + [
    pytest.param("large window", False, marks=pytest.mark.slow)])
def test_nothing_is_repeated_after_loading(name, flip, tmp_path, no_calculation):
    qubits, duration, how = CALCULATIONS.get(name, LARGE_WINDOW)
    problem, perturbation = problem_on(qubits, duration, flip)
    result, file = problem.compute(**how), tmp_path / "problem.pathtube"
    assert result.settings["method"] == how["method"]
    slope = result.derivative(perturbation)
    problem.save(file, states=True)
    no_calculation()
    loaded = pt.load_problem(file).result
    assert type(loaded) is type(result) and loaded.value == result.value and "_expectation" not in vars(loaded)
    again = loaded.derivative(perturbation)
    assert (again.value, again.estimated_error) == pytest.approx((slope.value, slope.estimated_error), abs=1e-9)
    if how["method"] == "path_tube":
        for time in (0.0, duration / 2, duration):
            tube, same = result.path_tube(time), loaded.path_tube(time)
            assert np.array_equal(tube.contributions, same.contributions) and np.array_equal(tube.configurations, same.configurations)
            assert tube.time == same.time and tube.groups == same.groups
        assert loaded.value_shift == result.value_shift


def test_a_result_that_was_loaded_can_be_saved_onto_the_same_file(tmp_path, no_calculation):
    problem, _ = problem_on(SQUARE, 0.4)
    result, file = problem.compute(method="path_tube", max_configurations=64), tmp_path / "problem.pathtube"
    problem.save(file, states=True)
    no_calculation()
    for _ in range(2):
        loaded = pt.load_problem(file)
        loaded.save(file, states=True)
    assert np.array_equal(pt.load_problem(file).result.path_tube(0.2).contributions, result.path_tube(0.2).contributions)
    assert [path.name for path in tmp_path.iterdir()] == ["problem.pathtube"]


def test_circuits_and_averages(tmp_path, no_calculation):
    random, gates = np.random.default_rng(5), []
    for layer in range(4):
        gates += [pt.gates.rotation(letter, qubit, random.uniform(0, 3)) for qubit in range(8) for letter in "XZ"]
        gates += [pt.gates.iswap(qubit, qubit + 1) for qubit in range(layer % 2, 7, 2)]
    qubits, file = pt.Qubits(8), tmp_path / "problem.pathtube"
    problem = pt.otoc(pt.Circuit(gates), qubits.pauli_x[0], qubits.pauli_z[3], qubits.all_zeros())
    tube = problem.compute(method="path_tube", max_configurations=32).path_tube(2.0)
    problem.save(file, states=True)
    averaged = pt.load_problem(file)
    average = problem.compute(method="averaging", kept_worldlines=3, random_draws=4).value
    no_calculation()
    problem.save(tmp_path / "average.pathtube", states=True)                     # although the result is gone: there is nothing else to save
    assert np.array_equal(averaged.result.path_tube(2.0).contributions, tube.contributions)
    assert pt.load_problem(tmp_path / "average.pathtube").result.value == average


def test_the_text_is_the_same_as_without_the_states(tmp_path):
    problem, _ = problem_on(SQUARE, 0.4)
    problem.compute(method="path_tube", max_configurations=32)
    problem.save(tmp_path / "text.json")
    problem.save(tmp_path / "both.pathtube", states=True)
    with np.load(tmp_path / "both.pathtube", allow_pickle=False) as arrays:                       # any program with numpy can read it
        text = json.loads(arrays["problem.json"])
        assert arrays["run0/forward_amplitudes"].dtype == complex and arrays["run0/forward_configurations"].dtype == np.int64
    del text["states"], text["fingerprint_of_states"]
    assert text == json.loads((tmp_path / "text.json").read_text())


def test_text_about_the_states_that_was_changed(tmp_path):
    problem, _ = problem_on(SQUARE, 0.2)
    result, file = problem.compute(method="path_tube", max_configurations=32), tmp_path / "problem.pathtube"
    problem.save(file, states=True)
    with zipfile.ZipFile(file) as archive:
        entries = {entry: archive.read(entry) for entry in archive.namelist()}
    entries["problem.json"] = entries["problem.json"].replace(b'"flipped_qubits": []', b'"flipped_qubits": [0]')
    with zipfile.ZipFile(file, "w") as archive:
        for entry, contents in entries.items():
            archive.writestr(entry, contents)
    with pytest.warns(UserWarning, match="left out"):
        loaded = pt.load_problem(file)
    assert loaded.result.path_tube(0.1).contributions == pytest.approx(result.path_tube(0.1).contributions, abs=1e-9)


def test_links_and_other_files_stay(tmp_path):
    problem, _ = problem_on(SQUARE, 0.2)
    result = problem.compute(method="path_tube", max_configurations=32)
    (tmp_path / "link").symlink_to(tmp_path / "problem.pathtube")
    problem.save(tmp_path / "link", states=True)
    assert (tmp_path / "link").is_symlink() and pt.load_problem(tmp_path / "problem.pathtube").result.value == result.value


@pytest.mark.parametrize("place", range(20))
def test_a_damaged_archive_is_reported(place, tmp_path):
    """Every error is a ValueError, and if the text is unharmed the numbers are right."""
    problem, _ = problem_on(SQUARE, 0.2)
    result, file = problem.compute(method="path_tube", max_configurations=8), tmp_path / "problem.pathtube"
    problem.save(file, states=True)
    contents = bytearray(file.read_bytes())
    contents[-1 - place * 7] ^= 1 << place % 8                       # in the directory at the end of the archive
    file.write_bytes(contents)
    try:
        assert pt.load_problem(file).result.value == result.value
    except ValueError:
        pass


def test_without_a_result_there_are_no_states(tmp_path):
    problem, _ = problem_on(SQUARE, 0.4)
    with pytest.raises(ValueError, match="compute"):
        problem.save(tmp_path / "problem.pathtube", states=True)
    assert not list(tmp_path.iterdir())


def with_other_array(file, name, change):
    """The archive with one array changed, and with checksums that fit."""
    with zipfile.ZipFile(file) as archive:
        entries = {entry: archive.read(entry) for entry in archive.namelist()}
    array = change(np.load(io.BytesIO(entries[name])))
    entries[name] = io.BytesIO()
    np.save(entries[name], array)
    entries[name] = entries[name].getvalue()
    with zipfile.ZipFile(file, "w") as archive:
        for entry, contents in entries.items():
            archive.writestr(entry, contents)


@pytest.mark.parametrize("what", ["file is gone", "other file", "other version", "cut off", "flipped bit", "order", "too large", "too short",
                                  "wrong step", "other numbers"])
def test_states_that_cannot_be_used_are_computed_again(what, tmp_path, monkeypatch):
    problem, _ = problem_on(SQUARE, 0.2)
    result, file = problem.compute(method="path_tube", max_configurations=64), tmp_path / "problem.pathtube"
    shares = result.path_tube(0.1).contributions
    problem.save(file, states=True)
    if what == "other version":
        monkeypatch.setattr(pt, "__version__", "99.0")
    changes = {"order": ("run0/forward_configurations.npy", lambda array: array[::-1]),
               "too large": ("run0/backward_configurations.npy", lambda array: array + 2 ** 40),
               "too short": ("run0/frames.npy", lambda array: array[1:]), "wrong step": ("run0/forward_states.npy", lambda array: array + 10000),
               "other numbers": ("run0/forward_amplitudes.npy", lambda array: array[::-1])}
    if what in changes:
        with_other_array(file, *changes[what])
    loaded = pt.load_problem(file).result
    if what == "file is gone":
        file.unlink()
    elif what == "other file":
        problem.compute(method="path_tube", max_configurations=32)
        problem.save(file, states=True)
    elif what == "cut off":
        file.write_bytes(file.read_bytes()[:-1000])
    elif what == "flipped bit":
        contents = bytearray(file.read_bytes())
        contents[len(contents) // 2] ^= 1
        file.write_bytes(contents)
    if what == "other version":
        assert loaded.path_tube(0.1).contributions == pytest.approx(shares, abs=1e-9)
    else:
        with pytest.warns(UserWarning, match="calculation is repeated"):
            assert loaded.path_tube(0.1).contributions == pytest.approx(shares, abs=1e-9)
