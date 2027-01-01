"""Cases in which the estimated error of a derivative, or of a path tube, was once too small."""
import warnings

import numpy as np
import pytest

import pathtube as pt
from pathtube.path_tube import ladder

ENGINES = [("state_vector", {}), ("linked_clusters", {"largest_window": 6}), ("path_tube", {"max_configurations": 2048})]


def ising_chain(sites, observable, duration, time_step, order=2):
    qubits = pt.Qubits(sites)
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = -sum(z[i] * z[i + 1] for i in range(sites - 1)) - 0.9 * sum(x)
    return qubits, pt.expectation(z[observable], qubits.all_zeros(), pt.time_evolution(hamiltonian, duration, time_step=time_step, order=order))


def derivative(problem, perturbation, method="state_vector", **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return problem.compute(method=method, **options).derivative(with_respect_to=perturbation)


@pytest.mark.parametrize("duration, time_step, order, on_a_bond",
                         [(0.3, 0.1, 2, True), (0.9, 0.3, 2, True), (0.3, 0.1, 4, False), (0.6, 0.3, 2, True), (1.0, 0.2, 2, True),
                          (0.5, 0.1, 2, False)])
def test_the_number_of_time_steps_does_not_have_to_be_even(duration, time_step, order, on_a_bond):
    """Three steps become two when the time step is doubled, which is not twice the step."""
    qubits, problem = ising_chain(6, 3, duration, time_step, order)
    perturbation = qubits.pauli_z[2] * qubits.pauli_z[3] if on_a_bond else qubits.pauli_x[3]
    found, exact = derivative(problem, perturbation), derivative(ising_chain(6, 3, duration, time_step / 32, order)[1], perturbation)
    assert abs(found.value - exact.value) <= found.estimated_error < 0.2


@pytest.mark.parametrize("method, options", ENGINES)
@pytest.mark.parametrize("duration, time_step, site", [(1.2, 1.2, 1), (1.6, 0.8, 2), (2.0, 2.0, 2)])
def test_a_time_step_that_hides_an_influence_shows_in_the_error(method, options, duration, time_step, site):
    """With a few long steps, the field on a distant qubit never reaches the observable."""
    qubits, problem = ising_chain(6, 0, duration, time_step)
    perturbation = qubits.pauli_x[site]
    found, exact = derivative(problem, perturbation, method, **options), derivative(ising_chain(6, 0, duration, 0.01)[1], perturbation)
    assert abs(found.value - exact.value) <= found.estimated_error


@pytest.mark.parametrize("ones", [(0,), (0, 15)])
def test_the_error_of_the_time_step_sees_what_comes_from_far_away(ones):
    """A particle that starts far from the observable is in no small window."""
    qubits = pt.Qubits(16)
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hops = sum(x[i] * x[i + 1] + y[i] * y[i + 1] for i in range(15))
    hamiltonian = -0.5 * hops + 0.2 * sum((-1) ** i * z[i] for i in range(16))
    state = qubits.computational_basis_state([int(i in ones) for i in range(16)])
    problem, exact = (pt.expectation(z[8], state, pt.time_evolution(hamiltonian, 4.5, time_step=step)) for step in (0.5, 0.02))
    found = derivative(problem, hops, "linked_clusters", largest_window=16)
    assert abs(found.value - derivative(exact, hops).value) <= found.estimated_error


@pytest.mark.parametrize("method, options", ENGINES)
@pytest.mark.parametrize("on_both_qubits", [False, True])
def test_a_gate_that_conserves_an_axis_only_at_a_special_angle(method, options, on_both_qubits):
    """The coupling does not commute with Z, but the gate made from it does, because its angle is a multiple of pi/2."""
    qubits = pt.Qubits(2)
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    state, observable = qubits.product_state([[1, 0.5 + 0.3j], [1, 0.2 - 0.6j]]), z[0] * z[1] if on_both_qubits else z[0]

    def problem(strength):
        coupling = np.pi / 2 * (x[0] * x[1] + 2 ** -0.5 * y[0] * (y[1] - z[1])) + strength * z[0] * x[1]
        field = pt.time_evolution(0.7 * z[0], 1.0, time_step=1.0)
        return pt.expectation(observable, state, field.then(pt.time_evolution(coupling, 1.0, time_step=1.0)))

    higher, lower = (problem(strength).compute(method="state_vector").value for strength in (1e-4, -1e-4))
    assert abs((higher - lower) / 2e-4) > 0.3
    assert derivative(problem(0.0), z[0] * x[1], method, **options).value == pytest.approx((higher - lower) / 2e-4, abs=1e-6)


@pytest.mark.parametrize("configurations, qubits_per_group", [(16, 1), (32, 2)])
def test_a_kept_part_in_which_the_observable_vanishes_is_no_proof(configurations, qubits_per_group):
    """Most of the state is discarded here, and what is left says nothing about the correlation of the two ends."""
    qubits = pt.Qubits(10)
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = sum(x[i] * x[i + 1] + y[i] * y[i + 1] + 0.5 * z[i] * z[i + 1] for i in range(9))
    problem = pt.expectation(x[0] * y[9] - y[0] * x[9], qubits.neel_state(), pt.time_evolution(hamiltonian, 1.0, time_step=0.05))
    exact = problem.compute(method="state_vector").value
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = problem.compute(method="path_tube", target_error=0.05, max_configurations=configurations, qubits_per_group=qubits_per_group)
    assert abs(found.value - exact) <= found.estimated_error and not found.converged


@pytest.mark.parametrize("limit", [1, 3, 4, 7, 16, 100, 5000])
@pytest.mark.parametrize("runs", [3, 4])
def test_no_run_is_compared_with_itself(limit, runs):
    for adaptive in (False, True):
        numbers = ladder(limit, runs, adaptive)
        assert numbers == sorted(set(numbers)) and numbers[-1] == limit


def test_a_derivative_that_settles_before_something_arrives_from_outside():
    """A field holds the flipped spin at the end of the chain. The derivative settles there in small windows, but another one is on its way."""
    qubits = pt.Qubits(pt.Chain(23))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = 0.5 * sum(x[i] * x[i + 1] + y[i] * y[i + 1] + 0.68 * z[i] * z[i + 1] for i in range(22)) + 2.93 * z[0] + 0.001 * sum(z[1:])
    state = qubits.computational_basis_state([int(i in (0, 10)) for i in range(23)])
    problem = pt.expectation(z[0] * z[1], state, pt.time_evolution(hamiltonian, 6.0, time_step=0.05))
    exact = derivative(problem, z[1], target_error=1.0).value
    small = derivative(problem, z[1], "linked_clusters", target_error=0.03, largest_window=10)
    assert abs(small.value - exact) > 0.3 and small.estimated_error > 0.3
    found = derivative(problem, z[1], "linked_clusters", target_error=0.03)
    assert abs(found.value - exact) <= found.estimated_error < 0.03


def test_the_second_state_may_need_more_memory_than_there_is():
    """The given state conserves the number of ones, the second one does not."""
    qubits = pt.Qubits(pt.Chain(40))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = 0.5 * sum(x[i] * x[i + 1] + y[i] * y[i + 1] + 0.5 * z[i] * z[i + 1] for i in range(39)) + 0.001 * sum(z)
    state = qubits.computational_basis_state([int(i in (3, 22)) for i in range(40)])
    problem = pt.expectation(z[0], state, pt.time_evolution(hamiltonian, 6.0, time_step=0.1))
    with pytest.warns(UserWarning, match="not enough memory"):
        result = problem.compute(method="linked_clusters", target_error=1e-3, memory_limit=1e8, largest_window=30)
        assert result.derivative(z[22]).estimated_error == np.inf
