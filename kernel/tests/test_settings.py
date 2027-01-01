"""result.settings: what was chosen automatically, under the names of the arguments of time_evolution() and compute()."""
import numpy as np
import pytest

import pathtube as pt


def magnet(rows, columns, duration, **how):
    qubits = pt.Qubits(pt.SquareLattice(rows, columns))
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = -sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - 1.0 * sum(x)
    return pt.expectation(z[qubits.lattice.center], qubits.all_zeros(), pt.time_evolution(hamiltonian, duration, **how))


@pytest.mark.parametrize("rows, columns, duration, asked, method, sizes", [
    (3, 3, 0.8, dict(target_error=1e-3), "state_vector", set()),
    (6, 6, 0.6, dict(target_error=0.01), "linked_clusters", {"largest_window"}),
    pytest.param(6, 6, 0.5, dict(target_error=0.03, method="windowed_path_tube", max_configurations=256), "windowed_path_tube",
                 {"largest_window", "max_configurations", "selection", "qubits_per_group"}, marks=pytest.mark.slow),
    (4, 4, 0.5, dict(target_error=0.01, method="path_tube"), "path_tube", {"max_configurations", "selection", "qubits_per_group"}),
    (4, 4, 0.5, dict(method="path_tube", max_configurations=64, qubits_per_group=2, selection="amplitude"), "path_tube",
     {"max_configurations", "selection", "qubits_per_group"}),
])
def test_the_settings_repeat_the_calculation(rows, columns, duration, asked, method, sizes):
    result = magnet(rows, columns, duration).compute(**asked)
    settings = dict(result.settings)
    assert settings["method"] == method and settings["order"] == 2 and settings["memory_limit"] > 0
    assert set(settings) == {"method", "time_step", "order", "memory_limit"} | sizes
    steps = duration / settings["time_step"]
    assert steps == pytest.approx(round(steps))
    again = magnet(rows, columns, duration, time_step=settings.pop("time_step"), order=settings.pop("order"))
    if method != "path_tube":                                       # which has a fixed size only without a target
        settings["target_error"] = asked["target_error"]
    assert again.compute(**settings).value == pytest.approx(result.value, abs=1e-12)


def test_the_time_step_is_the_one_that_was_used_and_not_the_first_one():
    problem = magnet(3, 3, 0.8)
    loose, strict = problem.compute(target_error=0.03).settings, problem.compute(target_error=1e-5).settings
    assert strict["time_step"] < problem.evolution.time_step <= loose["time_step"]
    for result in (magnet(3, 3, 0.8, time_step=0.1, order=4).compute(target_error=0.1),):
        assert result.settings["time_step"] == pytest.approx(0.1) and result.settings["order"] == 4


def test_settings_can_always_be_passed_on():
    """Also those of an exact calculation with worldlines, of several terms with worldlines of their own, and of no evolution at all."""
    qubits = pt.Qubits(5)
    random, gates = np.random.default_rng(3), []
    for layer in range(4):
        gates += [pt.gates.rotation(letter, qubit, random.uniform(0, 3)) for qubit in range(5) for letter in "XZ"]
        gates += [pt.gates.controlled_not(qubit, qubit + 1) for qubit in range(layer % 2, 4, 2)]
    z = qubits.pauli_z
    for observable, kept in ((z[2], None), (z[2], 2), (z[1] + z[3], None), (z[1] + z[3], 2)):
        problem = pt.expectation(observable, qubits.all_zeros(), pt.Circuit(gates))
        result = problem.compute(method="averaging", kept_worldlines=kept, random_draws=None if kept is None else 16)
        arguments = {name: value for name, value in result.settings.items() if name not in ("time_step", "order")}
        assert problem.compute(**arguments).value == pytest.approx(result.value, abs=1e-10)
    still = magnet(3, 3, 0.0).compute().settings
    assert magnet(3, 3, 0.0, time_step=still["time_step"], order=still["order"]).compute().value == 1.0


def test_time_steps_of_evolutions():
    qubits = pt.Qubits(3)
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = z[0] * z[1] + z[1] * z[2] + sum(x)
    evolution = pt.time_evolution(hamiltonian, 1.0, time_step=0.3)               # four steps, because the duration is no multiple of 0.3
    assert evolution.time_step == pytest.approx(0.25)
    assert evolution.with_time_steps(0.5).time_step == pytest.approx(0.125)
    assert evolution.adjoint().time_step == pytest.approx(0.25)
    assert evolution.then(pt.time_evolution(hamiltonian, 1.0, time_step=0.5)).time_step == pytest.approx(0.5)
    driven = pt.time_evolution(lambda t: z[0] * z[1] + t * sum(x), 1.0, time_step=0.1)
    assert driven.time_step == pytest.approx(0.1) and driven.with_time_steps(0.5).time_step == pytest.approx(0.05)
    assert pt.Circuit([pt.gates.hadamard(0)]).time_step is None


def test_a_circuit_has_no_time_step():
    qubits = pt.Qubits(4)
    circuit = pt.Circuit([pt.gates.hadamard(0)] + [pt.gates.controlled_not(i, i + 1) for i in range(3)])
    problem = pt.expectation(qubits.pauli_z[0] * qubits.pauli_z[3], qubits.all_zeros(), circuit)
    assert problem.compute().settings["time_step"] is None and problem.compute().settings["order"] is None
    settings = problem.compute(kept_worldlines=2, random_draws=8).settings
    assert settings["method"] == "averaging" and len(settings["kept_worldlines"]) == 2 and settings["random_draws"] == 8


@pytest.mark.parametrize("rows, columns, method, sizes", [(3, 3, "state_vector", {}), (6, 6, "linked_clusters", {"largest_window"}),
                                                         (4, 4, "path_tube", {"max_configurations", "qubits_per_group"})])
def test_a_time_series_has_settings_too(rows, columns, method, sizes):
    series = magnet(rows, columns, 0.4).time_series(target_error=0.02, method=method)
    assert set(series.settings) == {"method", "time_step", "order", "memory_limit"} | set(sizes) and series.settings["method"] == method
    ratio = np.diff(series.times).max() / series.settings["time_step"]
    assert ratio == pytest.approx(round(ratio)) and ratio >= 1 - 1e-9          # the steps between two of the times can be shorter
