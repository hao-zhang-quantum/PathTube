"""Version 0.1.4: values extrapolated to all configurations, and gates that commute with the observable along any axis."""
import numpy as np
import pytest

import pathtube as pt
from pathtube import path_tube
from pathtube.solver import Solver


def tilted_chain(sites, duration):
    qubits = pt.Qubits(sites)
    z = qubits.pauli_z
    pairs = [(i, i + distance) for distance in (1, 2) for i in range(sites - distance)]
    hamiltonian = -sum(z[i] * z[j] for i, j in pairs) - 1.4 * sum(qubits.pauli_x) + 0.3 * sum(z)
    return pt.expectation(z[sites // 2], qubits.all_zeros(), pt.time_evolution(hamiltonian, duration, time_step=0.1))


@pytest.mark.parametrize("duration", [0.8, 1.2])
def test_the_extrapolated_value_is_closer_than_the_one_of_the_kept_state(duration):
    problem = tilted_chain(14, duration)
    exact = problem.compute(method="state_vector").value
    result = problem.compute(method="path_tube", max_configurations=1024)
    assert not result._run.is_exact
    assert abs(result.value - exact) < abs(result._run.value - exact) / 2
    assert abs(result.value - exact) < result.estimated_error


def test_a_quantity_that_every_kept_configuration_conserves_is_not_corrected():
    qubits = pt.Qubits(12)
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    heisenberg = sum(a[i] * a[i + 1] for a in (x, y, z) for i in range(11))
    problem = pt.expectation(sum(z) + 3.0, qubits.computational_basis_state([1, 0, 0] * 4), pt.time_evolution(heisenberg, 2.0, time_step=0.1))
    result = problem.compute(method="path_tube", max_configurations=64)
    assert result.discarded_weight > 0.1 and result._run.largest_shift == 0
    assert result.value == pytest.approx(7.0, abs=1e-8)


def test_the_first_run_is_corrected_but_not_extrapolated():
    problem = tilted_chain(12, 1.0)
    run = path_tube.run_once(problem, problem.simulation_plan(), 64, "path_tube")
    assert path_tube.best_value(run) == pytest.approx(run.corrected_value)
    assert path_tube.best_value(run, run) == pytest.approx(run.corrected_value)       # nothing to extrapolate from


def ring_with_kicks(sites, couple, kick, cycles):
    return pt.Circuit(cycles * ([couple(i, (i + 1) % sites, 0.7) for i in range(sites)] + [kick(i, 0.9) for i in range(sites)]))


def test_the_light_cone_does_not_depend_on_the_names_of_the_axes():
    qubits, gates = pt.Qubits(40), pt.gates
    s = 2 ** -0.5
    versions = [(gates.rotation_zz, gates.rotation_x, qubits.pauli_x, [1, 0], [s, s]),
                (gates.rotation_xx, gates.rotation_z, qubits.pauli_z, [s, s], [1, 0]),
                (gates.rotation_yy, gates.rotation_z, qubits.pauli_z, [s, 1j * s], [1, 0])]
    for along_the_field in (False, True):
        plans, values = [], []
        for couple, kick, pauli, across, along in versions:
            state = qubits.product_state([along if along_the_field else across] * 40)
            problem = pt.expectation(pauli[20], state, ring_with_kicks(40, couple, kick, 3))
            plans.append((problem.simulation_plan().active_qubits, problem.simulation_plan().gates_needed))
            values.append(abs(problem.compute(method="state_vector").value))
        assert plans[0][0] == 7 and len(set(plans)) == 1
        assert values == pytest.approx([values[0]] * 3, abs=1e-9)


def test_controlled_nots_that_commute_with_the_observable_are_dropped():
    qubits, gates = pt.Qubits(4), pt.gates
    state = qubits.product_state([[0.6, 0.8], [0.8, 0.6j], [1, 0], [0.6, -0.8]])
    circuit = pt.Circuit([gates.rotation_y(0, 0.4), gates.controlled_not(0, 1), gates.controlled_not(0, 2), gates.controlled_not(3, 2)])
    assert pt.expectation(qubits.pauli_z[0], state, circuit).simulation_plan().active_qubits == 1
    assert pt.expectation(qubits.pauli_x[2], state, circuit).simulation_plan().active_qubits == 1
    assert pt.expectation(qubits.pauli_z[2], state, circuit).simulation_plan().active_qubits == 3


@pytest.mark.parametrize("method", ["state_vector", "path_tube", "linked_clusters"])
@pytest.mark.parametrize("perturbation", ["ZZ", "YY", "XX", "X", "Z"])
def test_derivatives_when_the_couplings_commute_along_x(method, perturbation):
    sites, options = 8, {"max_configurations": 256} if method == "path_tube" else {}
    qubits = pt.Qubits(sites)
    pauli = {"X": qubits.pauli_x, "Y": qubits.pauli_y, "Z": qubits.pauli_z}
    hamiltonian = -sum(pauli["X"][i] * pauli["X"][i + 1] for i in range(sites - 1)) - 0.8 * sum(pauli["Z"])
    change = pauli[perturbation[0]][3] * (pauli[perturbation[1]][4] if len(perturbation) == 2 else 1)
    start = qubits.product_state([[np.cos(0.2 + 0.1 * k), np.sin(0.2 + 0.1 * k)] for k in range(sites)])

    def problem(strength, time_step=0.05):
        return pt.expectation(pauli["X"][4] * pauli["X"][3], start, pt.time_evolution(hamiltonian + strength * change, 0.7, time_step=time_step))

    reference = (problem(1e-3, 0.01).compute(method="state_vector").value - problem(-1e-3, 0.01).compute(method="state_vector").value) / 2e-3
    derivative = problem(0.0).compute(method=method, **options).derivative(with_respect_to=change)
    assert derivative.value == pytest.approx(reference, abs=5e-3)


def test_a_time_series_is_printed_in_one_line():
    qubits = pt.Qubits(6)
    hamiltonian = -sum(qubits.pauli_z[i] * qubits.pauli_z[i + 1] for i in range(5)) - sum(qubits.pauli_x)
    series = pt.expectation(qubits.pauli_z[2], qubits.all_zeros(), pt.time_evolution(hamiltonian, 1.0)).time_series()
    text = str(series)
    assert text == repr(series) and "\n" not in text and "array" not in text
    assert text.startswith(f"time series with {len(series.times)} times from 0 to 1, target reached at {len(series.times)} of them, estimated error")


@pytest.mark.parametrize("method, options", [("state_vector", {}), ("linked_clusters", {"largest_window": 10}),
                                             ("path_tube", {"max_configurations": 4096})])
@pytest.mark.parametrize("change", ["field", "coupling", "other axis"])
def test_the_error_of_a_derivative_contains_the_time_step(method, options, change):
    sites = 10
    qubits = pt.Qubits(sites)
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = -sum(z[i] * z[i + 1] for i in range(sites - 1)) - 0.9 * sum(x)
    perturbation = {"field": x[5], "coupling": z[4] * z[5], "other axis": x[4] * x[5]}[change]

    def derivative(time_step, method, **options):
        problem = pt.expectation(x[5], qubits.all_zeros(), pt.time_evolution(hamiltonian, 1.6, time_step=time_step))
        return problem.compute(method=method, **options).derivative(with_respect_to=perturbation)

    exact, of_the_windows = derivative(0.005, "state_vector").value, 0.015 if method == "linked_clusters" else 0.0
    for time_step in (0.4, 0.2, 0.1):
        found = derivative(time_step, method, **options)
        assert 1e-6 < abs(found.value - exact) < found.estimated_error < 20 * abs(found.value - exact) + 1e-3 + of_the_windows


def test_the_derivative_of_a_circuit_has_no_time_step():
    qubits = pt.Qubits(3)
    evolution = pt.time_evolution(-qubits.pauli_x[0], 1.0, time_step=1.0).then(pt.gates.controlled_not(0, 1))
    derivative = pt.expectation(qubits.pauli_z[0], qubits.all_zeros(), evolution).compute().derivative(with_respect_to=qubits.pauli_x[0])
    assert derivative.value == pytest.approx(2 * np.sin(2), abs=1e-9) or derivative.value == pytest.approx(-2 * np.sin(2), abs=1e-9)
    assert derivative.estimated_error < 1e-9


def ladder(rungs, duration):
    """Hopping on a ladder, which conserves the number of ones."""
    qubits = pt.Qubits(2 * rungs)
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    pairs = [(i, i + 2) for i in range(2 * rungs - 2)] + [(i, i + 1) for i in range(0, 2 * rungs, 2)]
    state = qubits.computational_basis_state([(i // 2 + i) % 2 for i in range(2 * rungs)])
    return pt.expectation(z[rungs], state, pt.time_evolution(sum(x[i] * x[j] + y[i] * y[j] for i, j in pairs), duration, time_step=0.1))


def test_asking_for_larger_windows_never_gives_smaller_ones():
    qubits = pt.Qubits(pt.SquareLattice(8, 8))
    hamiltonian = -sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds) - sum(qubits.pauli_x)
    problem = pt.expectation(qubits.pauli_z[4, 4], qubits.all_zeros(), pt.time_evolution(hamiltonian, 1.0, time_step=0.1))

    def sizes(largest_window):
        return Solver(problem, "linked_clusters", 0.01, 4e9, largest_window, None, 4).sizes

    assert set(sizes(None)) <= set(sizes(28)) and sizes(None)[-1] > 25
    assert all(sizes(smaller)[-1] <= sizes(smaller + 1)[-1] <= smaller + 1 for smaller in range(16, 29))


def test_windows_of_a_conserving_evolution_do_not_skip_an_affordable_size():
    """Up to 30 sites are allowed there. If they take too long, those with 28 are still there."""
    qubits = pt.Qubits(pt.SquareLattice(10, 10))
    letters = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    heisenberg = 0.25 * sum(letter[i] * letter[j] for i, j in qubits.lattice.bonds for letter in letters)
    problem = pt.expectation(qubits.pauli_z[5, 5], qubits.neel_state(), pt.time_evolution(heisenberg, 1.6))
    assert Solver(problem, "linked_clusters", 0.02, 8e9, None, None, 4).sizes[-3:] == [25, 28, 30]


def test_the_second_state_is_followed_where_it_is_cheap():
    """Exact calculations for the given state are so short here that a share of their time would not be enough for the second state, and its old
    change in small windows would stay in the estimated error, which was 0.6."""
    with pytest.warns(UserWarning):
        found = ladder(40, 2.2).compute(method="linked_clusters", largest_window=24, target_error=0.01)
    given, second = found._series.histories
    assert len(second) == len(given) and 0.02 < found.window_error < 0.1
