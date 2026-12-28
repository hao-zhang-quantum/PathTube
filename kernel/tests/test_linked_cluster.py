import numpy as np
import pytest
from exact import exact_expectation

import pathtube as pt
from pathtube import linked_cluster


def heisenberg(qubits):
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    return 0.25 * sum(x[i] * x[j] + y[i] * y[j] + z[i] * z[j] for i, j in qubits.lattice.bonds)


@pytest.mark.parametrize("duration", [0.1, 1.0])
def test_groups_on_a_square_lattice_are_plaquettes(duration):
    qubits = pt.Qubits(pt.SquareLattice(6, 6))
    evolution = pt.time_evolution(heisenberg(qubits), duration, time_step=0.1)
    groups = pt.expectation(qubits.pauli_z[3, 3] + 0.1 * sum(qubits.pauli_x), qubits.neel_state(), evolution).simulation_plan().groups
    assert len(groups) == 9
    for first, *others in groups:
        assert others == [first + 1, first + 6, first + 7]


def test_plaquettes_survive_the_causal_cone():
    qubits = pt.Qubits(pt.SquareLattice(6, 6))
    hamiltonian = -1.0 * sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds) - sum(qubits.pauli_x)
    plan = pt.expectation(qubits.pauli_z[3, 3], qubits.all_zeros(), pt.time_evolution(hamiltonian, 0.5, time_step=0.05)).simulation_plan()
    assert plan.gates_needed < plan.gates_given and len(plan.groups) == 9


@pytest.mark.parametrize("shape", [(3, 5), (4, 4), (2, 7), (1, 9)])
def test_windows_count_every_site_once(shape):
    """Without interactions the windows must add up to the exact value, whatever their size."""
    qubits = pt.Qubits(pt.SquareLattice(*shape))
    fields = np.random.default_rng(1).normal(size=len(qubits))
    hamiltonian = sum(float(fields[i]) * qubits.pauli_x[i] for i in range(len(qubits)))
    evolution = pt.time_evolution(hamiltonian, 1.0, time_step=0.5)
    observable = 0.5 + sum(qubits.pauli_z) / len(qubits)
    expectation = pt.expectation(observable, qubits.neel_state(), evolution)
    result = expectation.compute(method="linked_clusters", largest_window=8)
    assert result.value == pytest.approx(exact_expectation(observable, qubits.neel_state(), evolution), abs=1e-10)


def test_window_shapes_grow_evenly():
    def shapes(lattice, largest_window):
        qubits = pt.Qubits(lattice)
        evolution = pt.time_evolution(heisenberg(qubits), 0.1, time_step=0.1)
        return linked_cluster.window_shapes(pt.expectation(qubits.pauli_z[len(qubits) // 2], qubits.neel_state(), evolution), largest_window)

    assert shapes(pt.SquareLattice(6, 6), 25) == [(2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (4, 5), (5, 5)]
    assert shapes(pt.SquareLattice(3, 8), 20) == [(2, 2), (2, 3), (3, 3), (3, 4), (3, 5), (3, 6)]
    assert shapes(pt.Chain(12), 25)[-1] == (1, 12)


def test_equal_windows_are_computed_once(monkeypatch):
    qubits, solved = pt.Qubits(pt.SquareLattice(8, 9)), []
    evolve = linked_cluster.StateVector.expectation_values
    monkeypatch.setattr(linked_cluster.StateVector, "expectation_values", lambda self, *a: solved.append(1) or evolve(self, *a))
    for hamiltonian, state, most in ((heisenberg(qubits), qubits.neel_state(), 4),
                                     (sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds) + sum(qubits.pauli_x),
                                      qubits.all_zeros(), 1)):
        expectation = pt.expectation(sum(qubits.pauli_z), state, pt.time_evolution(hamiltonian, 0.2, time_step=0.1))
        solved.clear()
        linked_cluster.WindowProblems(expectation, [0.2]).solve((3, 3))
        assert len(solved) <= most


@pytest.mark.parametrize("shape", [(3, 4), (1, 11)])
def test_linked_clusters_agree_with_the_exact_value(shape):
    """A disordered model without any symmetry, and an observable with one- and two-site terms."""
    qubits, generator = pt.Qubits(pt.SquareLattice(*shape)), np.random.default_rng(2)
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = heisenberg(qubits) + sum(float(h) * x[i] + 0.2 * z[i] for i, h in enumerate(generator.normal(size=len(qubits))))
    observable = 0.3 + 0.5 * z[5] + sum(float(c) * x[i] * y[j] for c, (i, j) in zip(generator.normal(size=99), qubits.lattice.bonds)) / 10
    evolution, state = pt.time_evolution(hamiltonian, 0.6, time_step=0.1), qubits.neel_state()
    expectation, exact = pt.expectation(observable, state, evolution), exact_expectation(observable, state, evolution)
    result = expectation.compute(method="linked_clusters", largest_window=9, target_error=0.05)
    assert abs(result.value - exact) < result.window_error
    assert expectation.compute(method="linked_clusters", target_error=1e-9).value == pytest.approx(exact, abs=1e-9)
    perturbation = sum(z[i] * z[j] for i, j in qubits.lattice.bonds) + x[5]
    whole = expectation.compute(method="state_vector").derivative(perturbation)
    derivative = result.derivative(perturbation)
    assert whole.estimated_error == 0 and abs(derivative.value - whole.value) < derivative.estimated_error
    with pytest.raises(ValueError, match="path_tube"):
        result.path_tube(0.2)


def test_time_series_from_windows():
    qubits = pt.Qubits(pt.SquareLattice(3, 5))
    evolution, observable = pt.time_evolution(heisenberg(qubits), 1.0, time_step=0.2), qubits.pauli_z[1, 2]
    expectation = pt.expectation(observable, qubits.neel_state(), evolution)
    exact = expectation.time_series(method="state_vector")
    series = expectation.time_series(method="linked_clusters", largest_window=12, target_error=0.1)
    assert np.allclose(series.times, np.arange(6) * 0.2) and np.all(np.abs(series.values - exact.values) <= series.estimated_errors + 1e-12)
    for index in (0, 2, 5):
        until_then = pt.Evolution([gate for gate in evolution.gates if gate.time <= series.times[index] + 1e-9])
        assert exact.values[index] == pytest.approx(exact_expectation(observable, qubits.neel_state(), until_then), abs=1e-10)
    single = expectation.compute(method="linked_clusters", largest_window=12, target_error=0.1)
    assert single.value == pytest.approx(series.values[-1], abs=1e-10)


def test_method_is_chosen_from_the_problem():
    def method(lattice, duration, **options):
        qubits = pt.Qubits(lattice)
        evolution = pt.time_evolution(heisenberg(qubits) + 0.5 * sum(qubits.pauli_x), duration)
        return type(pt.expectation(qubits.pauli_z[len(qubits) // 2], qubits.neel_state(), evolution).compute(target_error=0.05, **options)).__name__

    assert method(pt.SquareLattice(4, 4), 1.0) == "StateVectorResult"
    assert method(pt.SquareLattice(9, 9), 0.5) == "LinkedClusterResult"
    assert method(pt.SquareLattice(3, 7), 0.5, largest_window=4) == "StateVectorResult"                       # the windows are too small
    assert method(pt.SquareLattice(3, 7), 0.5, largest_window=4, memory_limit="30MB") == "PathTubeResult"     # and the memory as well


def test_what_does_not_fit_is_refused():
    qubits = pt.Qubits(pt.SquareLattice(6, 6))
    expectation = pt.expectation(qubits.pauli_x[14], qubits.neel_state(), pt.time_evolution(heisenberg(qubits), 0.3))
    with pytest.raises(ValueError, match="needs 145 GB"):
        expectation.compute(method="state_vector")
    with pytest.raises(ValueError, match="no window"):
        expectation.compute(method="linked_clusters", memory_limit=16)


@pytest.mark.parametrize("ones", [lambda row, column: column >= 3, lambda row, column: (row, column) == (2, 5)])
def test_windows_are_not_fooled_by_a_state_at_rest(ones):
    """Nothing happens near the observable until the domain wall, or the flipped qubit, makes itself felt there."""
    qubits = pt.Qubits(pt.SquareLattice(3, 6))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    state = qubits.computational_basis_state([int(ones(*qubits.lattice.position(site))) for site in range(18)])
    exchange = 0.25 * sum(x[i] * x[j] + y[i] * y[j] for i, j in qubits.lattice.bonds)
    expectation = pt.expectation(z[1, 0], state, pt.time_evolution(exchange, 6.0, time_step=0.2))
    exact = expectation.compute(method="state_vector", target_error=1).value
    result = expectation.compute(method="linked_clusters", largest_window=12, target_error=0.05)
    assert abs(result.value - exact) > 0.05 and not result.converged and result.window_error > abs(result.value - exact)
    series = expectation.time_series(method="linked_clusters", largest_window=12, target_error=0.05)
    assert not series.converged[-1] and expectation.compute(target_error=0.05).value == pytest.approx(exact, abs=1e-12)


def test_an_echo_is_not_left_to_windows():
    """In a small window far from the place where two Hamiltonians differ, the echo cancels, and the value would seem to be exact."""
    qubits = pt.Qubits(pt.SquareLattice(6, 6))
    hamiltonian = heisenberg(qubits) + 0.5 * sum(qubits.pauli_x)
    forward, perturbed = (pt.time_evolution(h, 1.0, time_step=0.1) for h in (hamiltonian, hamiltonian + 2.0 * qubits.pauli_x[0]))
    echo = pt.expectation(qubits.pauli_z[2, 2], qubits.neel_state(), forward.then(perturbed.adjoint()))
    assert linked_cluster.is_applicable(pt.expectation(qubits.pauli_z[2, 2], qubits.neel_state(), forward)) and not linked_cluster.is_applicable(echo)
    with pytest.raises(ValueError, match="echo"):
        echo.compute(method="linked_clusters")


def test_the_time_step_is_measured_on_windows():
    qubits = pt.Qubits(pt.SquareLattice(6, 6))
    expectation = pt.expectation(qubits.pauli_z[2, 2], qubits.neel_state(), pt.time_evolution(heisenberg(qubits), 0.5))
    result = expectation.compute()
    options = dict(method="linked_clusters", largest_window=12, target_error=1e-9)
    with pytest.warns(UserWarning, match="not reached"):
        same, fine = (result._expectation.with_evolution(result._expectation.evolution.with_time_steps(factor)).compute(**options) for factor in (1, 0.25))
    assert result.converged and abs(same.value - fine.value) < result.time_step_error
