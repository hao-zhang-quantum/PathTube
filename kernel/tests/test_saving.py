"""A problem that is saved and loaded again has the same numbers, bit by bit, and keeps everything that compute() may use."""
import json

import numpy as np
import pytest

import pathtube as pt
from pathtube.compiler import cancel_inverse_pairs

QUBITS = pt.Qubits(pt.SquareLattice(3, 3))
X, Y, Z = QUBITS.pauli_x, QUBITS.pauli_y, QUBITS.pauli_z
MAGNET = -sum(Z[i] * Z[j] for i, j in QUBITS.lattice.bonds) - 0.7 * sum(X) + 0.1 * sum(Y[:3]) + 0.3


def random_circuit(seed=1, layers=4):
    random, gates = np.random.default_rng(seed), []
    for layer in range(layers):
        gates += [pt.gates.rotation(letter, qubit, random.uniform(0, 3)) for qubit in range(9) for letter in "XZ"]
        gates += [pt.gates.iswap(qubit, qubit + 1) for qubit in range(layer % 2, 8, 2)]
    return pt.Circuit(gates, number_of_qubits=9)


def problem_from(evolution, observable=Z[4] * Z[5] + 0.25 * X[4] - 0.1, state=None):
    return pt.expectation(observable, state or QUBITS.neel_state(), evolution)


magnet, other_magnet = pt.time_evolution(MAGNET, 0.6), pt.time_evolution(MAGNET + 0.2 * X[0], 0.5, time_step=0.1, order=4)
circuit, one_gate = random_circuit(), pt.Circuit([pt.gates.hadamard(0)])
PROBLEMS = {
    "time evolution": problem_from(magnet),
    "given time step": problem_from(other_magnet),
    "backwards": problem_from(pt.time_evolution(MAGNET, -0.4)),
    "joined": problem_from(magnet.then(pt.gates.hadamard(3)).then(other_magnet).then(X[2] * Z[3])),
    "echo": problem_from(magnet.then(X[0]).then(magnet.adjoint())),
    "twice": problem_from(magnet.then(magnet)),
    "other time steps": problem_from(magnet.with_time_steps(0.5).then(one_gate)),
    "circuit": problem_from(circuit),
    "otoc": pt.otoc(circuit, X[0], Z[4], QUBITS.all_zeros(), order=2),
    "one inverse gate": problem_from(one_gate.adjoint()),
    "gates of an evolution": problem_from(pt.Evolution(magnet.gates[:40])),
    "nothing": problem_from(pt.Evolution([])),
    "random state": problem_from(magnet, state=QUBITS.product_state(np.random.default_rng(3).normal(size=(9, 2, 2)) @ [1, 1j])),
}


def origins_from_zero(gates):
    """The origins, with the blocks numbered in the order in which they occur."""
    blocks = {}
    return [(blocks.setdefault(abs(gate.origin) >> 40, len(blocks)), abs(gate.origin) % 2 ** 40, gate.origin > 0) for gate in gates]


@pytest.mark.parametrize("name", PROBLEMS)
def test_everything_is_the_same_after_loading(name, tmp_path):
    problem, file = PROBLEMS[name], tmp_path / "problem.json"
    problem.save(file)
    loaded = pt.load_problem(file)
    loaded.save(tmp_path / "again.json")
    assert (tmp_path / "again.json").read_text() == file.read_text()
    assert loaded.observable.terms == problem.observable.terms and loaded.constant == problem.constant
    assert np.array_equal(loaded.initial_state.single_qubit_states, problem.initial_state.single_qubit_states)
    for factor in (1, 0.5):                                     # the time step can still be changed
        before, after = problem.evolution.with_time_steps(factor), loaded.evolution.with_time_steps(factor)
        assert (type(after), len(after), after.duration, after.time_step) == (type(before), len(before), before.duration, before.time_step)
        for gate, same in zip(before.gates, after.gates):
            assert np.array_equal(gate.matrix, same.matrix)
            assert (gate.qubits, gate.time, gate.instantaneous) == (same.qubits, same.time, same.instantaneous)
            assert (gate.generator is None) == (same.generator is None)
            assert gate.generator is None or np.array_equal(gate.generator.hamiltonian, same.generator.hamiltonian)
            assert gate.generator is None or gate.generator.duration == same.generator.duration
        assert origins_from_zero(before.gates) == origins_from_zero(after.gates)
        assert len(cancel_inverse_pairs(before.gates)) == len(cancel_inverse_pairs(after.gates))
    for target in (0.05, 1e-4):
        first, second = problem.compute(target_error=target), loaded.compute(target_error=target)
        assert first.settings == second.settings
        assert (first.value, first.estimated_error) == pytest.approx((second.value, second.estimated_error), abs=1e-10)


@pytest.mark.parametrize("name, how", [("time evolution", dict(method="path_tube", max_configurations=64)),
                                       ("echo", dict(method="path_tube", max_configurations=64)),
                                       ("otoc", dict(kept_worldlines=3, random_draws=8))])
def test_the_other_engines_give_the_same_values(name, how, tmp_path):
    PROBLEMS[name].save(tmp_path / "problem.json")
    first, second = PROBLEMS[name].compute(**how), pt.load_problem(tmp_path / "problem.json").compute(**how)
    assert first.settings == second.settings
    # The linear algebra library rounds differently from run to run, also for one and the same problem.
    assert (first.value, first.estimated_error) == pytest.approx((second.value, second.estimated_error), abs=1e-10)


def test_derivatives_after_loading(tmp_path):
    PROBLEMS["time evolution"].save(tmp_path / "problem.json")
    first, second = (problem.compute(target_error=1e-3).derivative(sum(X)) for problem in (PROBLEMS["time evolution"],
                                                                                          pt.load_problem(tmp_path / "problem.json")))
    assert (first.value, first.estimated_error) == pytest.approx((second.value, second.estimated_error), abs=1e-10)


def test_a_time_evolution_is_stored_as_its_hamiltonian(tmp_path):
    PROBLEMS["time evolution"].save(str(tmp_path / "problem.json"))
    contents = json.loads((tmp_path / "problem.json").read_text())
    assert contents["evolutions"][0]["hamiltonian"]["Z0 Z1"] == -1 and contents["evolutions"][0]["automatic"] is True
    assert contents["evolutions"][0]["hamiltonian"][""] == 0.3 and "gates" not in contents["evolutions"][0]


def test_a_long_chain_of_evolutions(tmp_path):
    evolution = magnet
    for _ in range(1500):                                       # more than Python allows for recursions
        evolution = evolution.then(one_gate)
    problem_from(evolution).save(tmp_path / "problem.json")
    assert len(pt.load_problem(tmp_path / "problem.json").evolution) == len(evolution)


def test_a_function_of_time_cannot_be_saved(tmp_path):
    driven = pt.time_evolution(lambda time: MAGNET + time * X[0], 0.5, time_step=0.1)
    for evolution in (driven, driven.adjoint(), magnet.then(driven), driven.with_time_steps(0.5)):
        with pytest.raises(ValueError, match="time-dependent"):
            problem_from(evolution).save(tmp_path / "problem.json")
    assert not (tmp_path / "problem.json").exists()


@pytest.mark.parametrize("change, message", [
    (lambda text: "no problem", "not a problem"), (lambda text: "[1]", "not a problem"), (lambda text: text[:100], "not a problem"),
    (lambda text: text.replace('"version": 1', '"version": 2'), "newer version"), (lambda text: text.replace('"order"', '"odrer"'), "damaged"),
    (lambda text: text.replace("Z0 Z1", "Z0 Q1"), "Pauli string"), (lambda text: text.replace("Z0 Z1", "Z1 Z0"), "increase"),
    (lambda text: text.replace('"time_evolution"', '"magic"'), "damaged")])
def test_files_that_are_not_right(change, message, tmp_path):
    file = tmp_path / "problem.json"
    PROBLEMS["time evolution"].save(file)
    file.write_text(change(file.read_text()))
    with pytest.raises(ValueError, match=message):
        pt.load_problem(file)


def test_a_matrix_in_the_file_has_to_be_unitary(tmp_path):
    file = tmp_path / "problem.json"
    problem_from(one_gate).save(file)
    contents = json.loads(file.read_text())
    contents["evolutions"][0]["matrices"][0]["matrix"][0][0] = 2.0
    file.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match="unitary"):
        pt.load_problem(file)


def test_settings_can_be_written_to_a_file_too():
    for name, how in (("time evolution", {}), ("otoc", dict(kept_worldlines=3, random_draws=8)), ("time evolution", dict(method="path_tube"))):
        settings = PROBLEMS[name].compute(**how).settings
        assert json.loads(json.dumps(settings)) == settings


def test_numbers_of_numpy_and_the_step_that_was_chosen(tmp_path):
    qubits = pt.Qubits(3)
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian, file = z[0] * z[1] + z[1] * z[2] + 0.7 * sum(x), tmp_path / "problem.json"
    for how in (dict(duration=0.7, time_step=np.float32(0.35)), dict(duration=np.float32(0.3)), dict(duration=0.7, order=np.int64(4)),
                dict(duration=0.0)):
        problem = pt.expectation(z[1], qubits.all_zeros(), pt.time_evolution(hamiltonian, **how))
        problem.save(file)
        loaded = pt.load_problem(file)
        assert len(loaded.evolution.gates) == len(problem.evolution.gates) and loaded.evolution.time_step == problem.evolution.time_step
        assert loaded.evolution.splitting.automatic == problem.evolution.splitting.automatic == ("time_step" not in how)


def test_the_file_does_not_depend_on_the_rule_for_the_first_step(tmp_path, monkeypatch):
    qubits = pt.Qubits(3)
    x, z = qubits.pauli_x, qubits.pauli_z
    evolution = pt.time_evolution(z[0] * z[1] + z[1] * z[2] + 0.7 * sum(x), 1.0)
    problem, file = pt.expectation(z[1], qubits.all_zeros(), evolution.with_time_steps(0.5)), tmp_path / "problem.json"
    problem.save(file)
    step = json.loads(file.read_text())["evolutions"][0]["time_step"]
    assert step == evolution.time_step and pt.load_problem(file).evolution.time_step == evolution.time_step / 2


def test_a_problem_in_other_names_is_saved_in_those_of_the_user(tmp_path):
    qubits = pt.Qubits(3)
    x, z = qubits.pauli_x, qubits.pauli_z
    problem = pt.expectation(z[0] + z[1], qubits.all_zeros(), pt.time_evolution(z[0] * z[1] + z[1] * z[2] + 0.7 * sum(x) + 0.3 * z[0], 1.0))
    problem.with_flips(frozenset({0})).save(tmp_path / "problem.json")
    assert pt.load_problem(tmp_path / "problem.json").compute().value == pytest.approx(problem.compute().value, abs=1e-12)


def test_matrices_that_were_rounded(tmp_path):
    """A gate may deviate from a unitary matrix by 1e-10, and its adjoint a little more."""
    random = np.random.default_rng(0)
    for _ in range(50):
        matrix = np.linalg.qr(random.normal(size=(4, 4)) + 1j * random.normal(size=(4, 4)))[0].round(10)
        try:
            circuit = pt.Circuit([pt.Gate(matrix, (0, 1))])
        except ValueError:
            continue
        qubits = pt.Qubits(2)
        problem = pt.otoc(circuit, qubits.pauli_x[0], qubits.pauli_z[1], qubits.all_zeros())
        problem.save(tmp_path / "problem.json")
        pt.load_problem(tmp_path / "problem.json")


def damaged_files():
    return {
        "one time too few": lambda c: c["evolutions"][-1]["times"].pop(),
        "one gate too few": lambda c: c["evolutions"][-1]["gates"].pop(),
        "negative matrix": lambda c: c["evolutions"][-1]["gates"][0].__setitem__(1, -1),
        "half a qubit": lambda c: c["evolutions"][-1]["gates"][0][0].__setitem__(0, 0.9),
        "infinite time": lambda c: c["evolutions"][-1].update(duration=1e999),
        "time before zero": lambda c: c["evolutions"][-1]["times"].__setitem__(0, -1.0),
        "two names for a qubit": lambda c: c["observable"].update(Z01=0.5),
        "words for the step": lambda c: c.update(evolutions=[dict(kind="time_evolution", hamiltonian={"Z0": 1.0}, duration=1.0, time_step=0.1,
                                                                  automatic="false", order=2, origins=0)]),
        "no version": lambda c: c.pop("version"),
        "version in words": lambda c: c.update(version="one"),
        "three-qubit term": lambda c: c.update(evolutions=[dict(kind="time_evolution", hamiltonian={"Z0 Z1 Z2": 1.0}, duration=1.0, time_step=0.1,
                                                                automatic=False, order=2, origins=0)]),
        "negative part": lambda c: c["evolutions"].append(dict(kind="with_time_steps", of=-1, factor=0.5)),
    }


@pytest.mark.parametrize("name", damaged_files())
def test_damage_of_every_kind_is_reported(name, tmp_path):
    qubits, file = pt.Qubits(3), tmp_path / "problem.json"
    circuit = pt.Circuit([pt.gates.hadamard(0), pt.gates.controlled_not(0, 1), pt.gates.rotation("X", 2, 0.3)])
    pt.expectation(qubits.pauli_z[1], qubits.all_zeros(), circuit).save(file)
    contents = json.loads(file.read_text())
    damaged_files()[name](contents)
    file.write_text(json.dumps(contents))
    with pytest.raises(ValueError):
        pt.load_problem(file)


@pytest.mark.parametrize("text", ["[" * 100000, '{"format": "PathTube problem", "version": NaN}',
                                  '{"format": "PathTube problem", "version": 1, "version": 1}'])
def test_texts_that_no_program_wrote(text, tmp_path):
    (tmp_path / "problem.json").write_text(text)
    with pytest.raises(ValueError):
        pt.load_problem(tmp_path / "problem.json")
