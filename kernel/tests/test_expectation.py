import numpy as np
import pytest
from exact import exact_expectation

import pathtube as pt


def chain(number_of_qubits):
    return [(i, i + 1) for i in range(number_of_qubits - 1)]


def tilted_ising(qubits, bonds, longitudinal=0.5):
    x, z = qubits.pauli_x, qubits.pauli_z
    return -sum(z[i] * z[j] for i, j in bonds) - 1.05 * sum(x) - longitudinal * sum(z)


def heisenberg(qubits, bonds):
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    return 0.25 * sum(x[i] * x[j] + y[i] * y[j] + z[i] * z[j] for i, j in bonds)


def random_circuit(number_of_qubits, number_of_layers, seed):
    generator, gates = np.random.default_rng(seed), []
    for layer in range(number_of_layers):
        for qubit in range(number_of_qubits):
            gates.append(pt.gates.rotation("XYZ"[generator.integers(3)], qubit, generator.uniform(0, 2 * np.pi)))
        for first in range(layer % 2, number_of_qubits - 1, 2):
            pair = (first, first + 1) if generator.integers(2) else (first + 1, first)
            gates.append(pt.gates.fermionic_simulation(*pair, *generator.uniform(0, np.pi, 2)))
    return pt.Circuit(gates)


EVERYTHING = 10 ** 6      # more configurations than the small systems have, so that nothing is discarded


@pytest.mark.parametrize("qubits_per_group", [1, 2, 3])
def test_random_circuit_is_exact_without_truncation(qubits_per_group):
    qubits, circuit = pt.Qubits(8), random_circuit(8, 6, seed=3)
    state = qubits.product_state(np.random.default_rng(4).normal(size=(8, 2)) + 1j * np.random.default_rng(5).normal(size=(8, 2)))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    observable = 0.3 + z[2] * x[5] - 0.7 * y[1] + 0.2 * x[0] * y[3] * z[4] * z[7]
    result = pt.expectation(observable, state, circuit).compute(max_configurations=EVERYTHING, qubits_per_group=qubits_per_group)
    assert result.value == pytest.approx(exact_expectation(observable, state, circuit), abs=1e-10)
    assert result.estimated_error < 1e-10


@pytest.mark.parametrize("order", [1, 2])
def test_otoc_is_exact_and_the_outer_gates_cancel(order):
    qubits, circuit = pt.Qubits(8), random_circuit(8, 4, seed=6)
    correlator = pt.otoc(circuit, qubits.pauli_x[6], qubits.pauli_z[1], qubits.all_zeros(), order=order)
    plan = correlator.simulation_plan()
    assert plan.gates_needed < plan.gates_given
    exact = exact_expectation(qubits.pauli_z[1], qubits.all_zeros(), correlator.evolution)
    assert correlator.compute(max_configurations=EVERYTHING).value == pytest.approx(exact, abs=1e-10)


def test_evolution_followed_by_its_adjoint_disappears():
    qubits, circuit = pt.Qubits(6), random_circuit(6, 5, seed=7)
    echo = pt.expectation(qubits.pauli_z[3], qubits.all_zeros(), circuit.then(circuit.adjoint()))
    assert echo.simulation_plan().gates_needed == 0
    assert echo.compute().value == pytest.approx(1.0)


def test_butterfly_operator_outside_the_causal_cone_has_no_effect():
    qubits, circuit = pt.Qubits(12), random_circuit(12, 2, seed=8)
    correlator = pt.otoc(circuit, qubits.pauli_x[11], qubits.pauli_z[0], qubits.all_zeros())
    assert correlator.simulation_plan().gates_needed == 0
    assert correlator.compute().value == pytest.approx(1.0)


def test_trotter_formula_converges_with_its_order():
    qubits = pt.Qubits(6)
    hamiltonian, observable, state = tilted_ising(qubits, chain(6)), qubits.pauli_z[2], qubits.all_zeros()
    energies, vectors = np.linalg.eigh(hamiltonian.matrix(range(6)))
    final = vectors @ (np.exp(-1j * energies) * vectors.conj().T[:, 0])
    exact = np.vdot(final, observable.matrix(range(6)) @ final).real
    for order in (2, 4):
        errors = [abs(exact_expectation(observable, state, pt.time_evolution(hamiltonian, 1.0, step, order)) - exact) for step in (0.2, 0.1)]
        assert errors[1] < errors[0] / 2 ** (order - 0.7)


def test_time_dependent_hamiltonian():
    """A single qubit in a field that grows linearly turns by the integral of the field."""
    qubits = pt.Qubits(1)
    evolution = pt.time_evolution(lambda time: time * qubits.pauli_x[0], duration=1.5, time_step=0.01)
    assert pt.expectation(qubits.pauli_z[0], qubits.all_zeros(), evolution).compute().value == pytest.approx(np.cos(1.5 ** 2), abs=1e-6)


@pytest.mark.parametrize("selection", ["path_tube", "amplitude"])
def test_truncated_dynamics_reaches_the_target(selection):
    qubits = pt.Qubits(12)
    evolution, state = pt.time_evolution(tilted_ising(qubits, chain(12)), 1.0, time_step=0.05), qubits.all_zeros()
    exact = exact_expectation(qubits.pauli_z[6], state, evolution)
    result = pt.expectation(qubits.pauli_z[6], state, evolution).compute(target_error=0.005, method="path_tube", selection=selection)
    assert result.converged and result.max_configurations < 2 ** 12
    assert abs(result.value - exact) < 0.01


def test_target_out_of_reach_is_reported():
    qubits = pt.Qubits(12)
    evolution = pt.time_evolution(heisenberg(qubits, chain(12)), 3.0, time_step=0.1)
    with pytest.warns(UserWarning, match="was not reached"):
        result = pt.expectation(qubits.pauli_z[5] * qubits.pauli_z[6], qubits.neel_state(), evolution).compute(1e-6, max_configurations=64)
    assert result.converged is False and result.max_configurations == 64


def test_time_series_agrees_with_exact_values():
    qubits, state = pt.Qubits(8), pt.Qubits(8).neel_state()
    hamiltonian, observable = heisenberg(qubits, chain(8)), qubits.pauli_z[3]
    evolution = pt.time_evolution(hamiltonian, 1.0, time_step=0.1)
    series = pt.expectation(observable, state, evolution).time_series(max_configurations=EVERYTHING)
    assert np.allclose(series.times, np.arange(11) * 0.1)
    for index in (0, 4, 10):
        until_then = pt.Evolution([gate for gate in evolution.gates if gate.time <= series.times[index] + 1e-9])
        assert series.values[index] == pytest.approx(exact_expectation(observable, state, until_then), abs=1e-10)


def test_derivatives_agree_with_finite_differences():
    qubits, state = pt.Qubits(7), pt.Qubits(7).all_zeros()
    bonds, observable = chain(7), qubits.pauli_z[3] * qubits.pauli_z[4]
    interaction = sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in bonds)
    perturbations = {"field": sum(qubits.pauli_x), "interaction": interaction, "single site": qubits.pauli_z[2]}
    hamiltonian = tilted_ising(qubits, bonds)

    def value(change):
        return exact_expectation(observable, state, pt.time_evolution(hamiltonian + change, 0.8, time_step=0.1))

    result = pt.expectation(observable, state, pt.time_evolution(hamiltonian, 0.8, time_step=0.1)).compute(max_configurations=EVERYTHING)
    for name, operator in perturbations.items():
        difference = (value(1e-4 * operator) - value(-1e-4 * operator)) / 2e-4
        assert result.derivative(with_respect_to=operator).value == pytest.approx(difference, abs=1e-6), name
    with pytest.raises(ValueError, match="no Hamiltonian term"):
        result.derivative(with_respect_to=qubits.pauli_z[0] * qubits.pauli_z[5])


def test_path_tube_contributions_add_up_to_the_value():
    qubits = pt.Qubits(10)
    evolution = pt.time_evolution(tilted_ising(qubits, chain(10)), 1.0, time_step=0.1)
    result = pt.expectation(qubits.pauli_z[4], qubits.all_zeros(), evolution).compute(max_configurations=EVERYTHING)
    for time in (0.0, 0.5, 1.0):
        tube = result.path_tube(time)
        assert tube.contributions.sum() == pytest.approx(result.value, abs=1e-10)
        assert abs(tube.contributions[:tube.width(0.01)].sum() - result.value) < 0.01
    assert result.path_tube(0.5).width(0.01) < len(result.path_tube(0.5).contributions)


@pytest.mark.parametrize("qubits_per_group", [1, 2, 4])
def test_conserved_magnetization_stays_conserved_under_truncation(qubits_per_group):
    qubits = pt.Qubits(12)
    evolution = pt.time_evolution(heisenberg(qubits, chain(12)), 2.0, time_step=0.1)
    expectation = pt.expectation(sum(qubits.pauli_z) * sum(qubits.pauli_z), qubits.neel_state(), evolution)
    assert expectation.compute(max_configurations=100, qubits_per_group=qubits_per_group).value == pytest.approx(0.0, abs=1e-8)
    everything = 924                          # the states of 12 qubits with 6 excitations
    result = expectation.compute(max_configurations=everything, qubits_per_group=qubits_per_group)
    assert result.truncation_error == 0


@pytest.mark.parametrize("options", [dict(method="state_vector"), dict(max_configurations=4096), dict(method="linked_clusters")])
def test_derivatives_are_as_accurate_as_the_time_step_allows(options):
    """X X does not commute with the Z Z terms, on whose qubits it is added. The error must still fall as the square of the time step."""
    qubits = pt.Qubits(pt.Chain(6))
    x, z = qubits.pauli_x, qubits.pauli_z
    added = sum(x[i] * x[i + 1] for i in range(5))

    def derivative(time_step, strength=0.0):
        hamiltonian = -sum(z[i] * z[i + 1] for i in range(5)) - 1.05 * sum(x) - 0.4 * sum(z) + strength * added
        return pt.expectation(z[2], qubits.all_zeros(), pt.time_evolution(hamiltonian, 1.0, time_step)).compute(target_error=9, **options)

    right = (derivative(0.005, 1e-4).value - derivative(0.005, -1e-4).value) / 2e-4
    errors = [abs(derivative(time_step).derivative(added).value - right) for time_step in (0.2, 0.1)]
    assert errors[0] < 0.1 and errors[1] < 0.3 * errors[0]


def test_diagonal_gates_carry_nothing_along_a_chain():
    """Commuting gates in a row have no order in time, so the causal cone grows by one site for all of them."""
    qubits = pt.Qubits(100)
    chain = pt.Circuit([pt.gates.controlled_z(i, i + 1) for i in range(99)])
    result = pt.expectation(qubits.pauli_x[89], qubits.product_state([[1, 0.5]] * 100), chain).compute()
    assert result.number_of_amplitudes == 8 and result.value == pytest.approx(0.288)
    hamiltonian = -sum(qubits.pauli_z[i] * qubits.pauli_z[i + 1] for i in range(99)) - 1.05 * sum(qubits.pauli_x)
    for site in (10, 89):
        expectation = pt.expectation(qubits.pauli_z[site], qubits.all_zeros(), pt.time_evolution(hamiltonian, 0.2, time_step=0.1))
        assert expectation.simulation_plan().active_qubits == 5


def test_a_few_qubits_of_many_are_a_small_problem():
    qubits = pt.Qubits(100)
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = -sum(z[i] * z[i + 1] for i in range(99)) - 1.05 * sum(x) - 0.5 * sum(z)
    evolution = pt.time_evolution(hamiltonian, 0.2, time_step=0.1)
    for expectation in (pt.expectation(z[50], qubits.all_zeros(), evolution), pt.otoc(evolution, x[52], z[50], qubits.all_zeros())):
        values = [expectation.compute().value, expectation.compute(method="state_vector").value, expectation.time_series().values[-1],
                  expectation.compute(max_configurations=2000).value]
        assert values == pytest.approx([values[0]] * 4, abs=1e-6)
    assert pt.expectation(z[50], qubits.all_zeros(), evolution).time_series(max_configurations=2000).values[-1] == pytest.approx(0.9222, abs=1e-3)


def test_windows_come_before_a_large_state_vector():
    qubits = pt.Qubits(pt.SquareLattice(4, 6))
    hamiltonian = -sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds) - 1.05 * sum(qubits.pauli_x)
    result = pt.expectation(qubits.pauli_z[1, 2], qubits.all_zeros(), pt.time_evolution(hamiltonian, 0.4)).compute()
    assert result.converged and result.method().startswith("exact windows")
