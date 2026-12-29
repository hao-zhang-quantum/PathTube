"""The error of the time step is measured, reported, and kept below the target."""
import numpy as np
import pytest

import pathtube as pt
from pathtube import time_step
from pathtube.drive import Drive
from pathtube.time_step import Clusters, refine_on_clusters


def quench(time_step=None, order=2, duration=1.2, observable=None):
    qubits = pt.Qubits(9)
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = -sum(z[i] * z[i + 1] for i in range(8)) - 1.05 * sum(x) - 0.5 * sum(z)
    energies, vectors = np.linalg.eigh(hamiltonian.matrix(range(9)))
    final = vectors @ (np.exp(-1j * duration * energies) * vectors.conj().T[:, 0])
    observable = z[4] if observable is None else observable(qubits)
    exact = np.vdot(final, observable.matrix(range(9)) @ final).real
    return pt.expectation(observable, qubits.all_zeros(), pt.time_evolution(hamiltonian, duration, time_step, order)), exact


@pytest.mark.parametrize("order, time_step", [(2, 0.2), (2, 0.05), (4, 0.3)])
def test_the_error_of_a_given_time_step_is_reported(order, time_step):
    expectation, exact = quench(time_step, order)
    result = expectation.compute(target_error=1)
    assert result.truncation_error == result.window_error == 0
    assert abs(result.value - exact) / 3 < result.time_step_error < 10 * abs(result.value - exact)
    assert len(result._expectation.evolution) == len(expectation.evolution)


@pytest.mark.parametrize("target", [0.03, 0.001])
def test_an_automatic_time_step_suits_the_target(target):
    expectation, exact = quench()
    result = expectation.compute(target_error=target)
    assert result.converged and abs(result.value - exact) < target
    coarse, fine = (len(quench()[0].compute(target_error=error)._expectation.evolution) for error in (0.1, 0.0005))
    assert coarse < len(expectation.evolution) < fine


def test_a_time_step_that_is_too_long_is_not_hidden():
    expectation, _ = quench(time_step=0.4)
    with pytest.warns(UserWarning, match="time step"):
        assert expectation.compute(target_error=0.001).converged is False


def test_time_series_includes_the_time_step():
    expectation, exact = quench(time_step=0.1)
    series = expectation.time_series()
    assert series.estimated_errors[0] == 0 and np.all(np.diff(series.estimated_errors) >= 0)
    assert abs(series.values[-1] - exact) < 2 * series.estimated_errors[-1]


def test_the_time_step_of_an_echo():
    qubits = pt.Qubits(6)
    x, z = qubits.pauli_x, qubits.pauli_z
    evolution = pt.time_evolution(sum(z[i] * z[i + 1] for i in range(5)) + 0.8 * sum(x) + 0.3 * sum(z), 1.0)
    correlator = pt.otoc(evolution, x[4], z[1], qubits.all_zeros())
    reference = pt.expectation(z[1], qubits.all_zeros(), correlator.evolution.with_time_steps(1 / 8)).compute(method="state_vector").value
    result = correlator.compute(target_error=0.003)
    assert result.converged and result.time_step_error > 0 and abs(result.value - reference) < 0.003
    assert pt.otoc(pt.Circuit([pt.gates.hadamard(0)]), x[4], z[1], qubits.all_zeros()).compute().time_step_error == 0


def test_an_observable_on_many_qubits():
    expectation, exact = quench(0.1, observable=lambda qubits: np.prod([qubits.pauli_z[i] for i in range(9)]))
    parity = expectation.compute(target_error=0.5)
    assert abs(parity.value - exact) < parity.time_step_error < 10 * abs(parity.value - exact)
    qubits, product = pt.Qubits(30), 1
    for i in range(30):
        product = product * qubits.pauli_z[i]
    evolution = pt.time_evolution(sum(qubits.pauli_x) + sum(qubits.pauli_z[i] * qubits.pauli_z[i + 1] for i in range(29)), 0.1, time_step=0.05)
    with pytest.warns(UserWarning, match="time step"):
        result = pt.expectation(product, qubits.all_zeros(), evolution).compute(method="path_tube", target_error=0.5, max_configurations=16)
    assert np.isnan(result.time_step_error) and np.isnan(result.estimated_error) and result.converged is False


def test_short_evolutions_have_a_time_step_error():
    """However short the evolution is, two different numbers of steps are compared."""
    qubits = pt.Qubits(8)
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = sum(x[i] * x[j] for i in range(8) for j in range(i)) + sum(z) + 0.5 * sum(qubits.pauli_y)
    expectation = pt.expectation(z[3], qubits.all_zeros(), pt.time_evolution(hamiltonian, 0.05))
    fine = pt.expectation(z[3], qubits.all_zeros(), pt.time_evolution(hamiltonian, 0.05, time_step=0.001)).compute(target_error=1).value
    result = expectation.compute(target_error=1e-6)
    assert result.converged and 0 < abs(result.value - fine) < 1e-6 and result.time_step_error > 0


def test_clusters_reach_the_inserted_operator():
    """The butterfly operator is far away. In a cluster without it, the echo would cancel and the error of the time step would seem to be zero."""
    qubits = pt.Qubits(pt.SquareLattice(3, 6))
    x, z = qubits.pauli_x, qubits.pauli_z
    evolution = pt.time_evolution(sum(z[i] * z[j] for i, j in qubits.lattice.bonds) + 1.5 * sum(x) + 0.3 * sum(z), 2.0, time_step=0.2)
    correlator = pt.otoc(evolution, x[2, 4], z[1, 1], qubits.all_zeros())
    clusters = Clusters(correlator)
    assert all(qubits.lattice.site(2, 4) in cluster and len(cluster) <= 14 for cluster in clusters.strings)
    fine, coarse = (correlator.with_evolution(correlator.evolution.with_time_steps(factor)).compute(target_error=1).value for factor in (1 / 4, 1))
    assert 1e-4 < abs(coarse - fine) < 3 * refine_on_clusters(correlator, None, 1e-3).errors[0]
    far = pt.otoc(pt.time_evolution(sum(pt.Qubits(40).pauli_x), 1.0), pt.Qubits(40).pauli_x[39], pt.Qubits(40).pauli_z[0], pt.Qubits(40).all_zeros())
    assert Clusters(far).are_small                       # there is no way to the operator, so it does not matter


@pytest.mark.parametrize("order", [2, 4])
def test_a_time_step_is_divided_where_the_hamiltonian_jumps(order):
    """The error falls as fast as for two evolutions that are joined at the jump."""
    qubits = pt.Qubits(3)
    x, z = qubits.pauli_x, qubits.pauli_z
    before, after = z[0] * z[1] + z[1] * z[2] + 2.0 * sum(x), z[0] * z[1] + z[1] * z[2] + 0.3 * sum(x) + sum(z)

    def value(function, time_step):
        return pt.expectation(z[1], qubits.all_zeros(), pt.time_evolution(function, 1.0, time_step, order)).compute(method="state_vector").value

    def ramped(time):
        return (1 + time) * (before if time < 0.4321 else after)

    errors = [abs(value(ramped, time_step) - value(ramped, 0.0125 if order == 4 else 0.005)) for time_step in (0.2, 0.1, 0.05)]
    assert errors[2] < errors[1] / 2 ** (order - 0.8) < errors[0] / 2 ** (2 * order - 1.6)


def test_the_jumps_of_a_hamiltonian_are_located():
    z, calls = pt.Qubits(1).pauli_z[0], []

    def jumps(function, duration=1.0):
        calls.clear()
        return Drive(lambda time: calls.append(time) or function(time) * z, duration, 0.1).jumps

    assert jumps(lambda time: 1.0 + 0.3 * np.sin(20 * time) + time ** 2) == [] and len(calls) < 150
    assert jumps(lambda time: 1.0) == [] and len(calls) < 100
    assert jumps(lambda time: (1.0 if 0.3123 < time < 0.3211 else 0.0) + time) == pytest.approx([0.3123, 0.3211], abs=1e-6)
    assert jumps(lambda time: 1.0 if time > -0.777 else 2.0, -1.0) == pytest.approx([0.777], abs=1e-6)
    assert jumps(lambda time: 1 / time) == [] or len(calls) < 1000         # undefined at the beginning
    noise = np.random.default_rng(1)
    jumps(lambda time: noise.normal())
    assert len(calls) < 1000


def test_a_hamiltonian_that_is_switched_suddenly():
    """With one sample of the Hamiltonian per step, a step and its half would put the switch at the same wrong place."""
    qubits = pt.Qubits(4)
    x, z = qubits.pauli_x, qubits.pauli_z
    ising = sum(z[i] * z[i + 1] for i in range(3))
    before, after = ising + 2.0 * sum(x), ising + 0.3 * sum(z)
    for switch in np.arange(0.4, 0.45, 0.005):
        protocol = pt.time_evolution(lambda time: before if time < switch else after, 1.0, time_step=0.05)
        result = pt.expectation(z[1], qubits.all_zeros(), protocol).compute(target_error=0.02)
        joined = pt.time_evolution(before, switch, 0.01).then(pt.time_evolution(after, 1.0 - switch, 0.01))
        right = pt.expectation(z[1], qubits.all_zeros(), joined).compute(target_error=1).value
        assert abs(result.value - right) < result.estimated_error + 1e-4


def test_a_pulse_shorter_than_half_a_time_step():
    """It lies within one time step, also after the step has been halved. Its error is seen only if the pulse itself is divided."""
    qubits = pt.Qubits(pt.Chain(6))
    x, z = qubits.pauli_x, qubits.pauli_z
    couplings = sum(z[i] * z[i + 1] for i in range(5)) + 0.5 * sum(z)
    pulse = couplings + np.pi / 0.08 * sum(x)
    parts = pt.time_evolution(couplings, 0.36, 0.002).then(pt.time_evolution(pulse, 0.04, 0.0005)).then(pt.time_evolution(couplings, 0.6, 0.002))
    state, options = qubits.product_state([[1, 1]] * 6), dict(target_error=0.01)
    right = pt.expectation(x[2], state, parts).compute(**options).value
    driven = pt.time_evolution(lambda time: pulse if 0.36 <= time < 0.40 else couplings, 1.0, time_step=0.1)
    result = pt.expectation(x[2], state, driven).compute(**options)
    assert abs(result.value - right) > 0.01 and not result.converged and result.time_step_error > abs(result.value - right)
    times = [sorted({gate.time for gate in driven.with_time_steps(factor).gates}) for factor in (1, 0.5)]
    assert set(times[0]) <= set(times[1]) and driven.with_time_steps(0.5).with_time_steps(0.5).duration == 1.0
    assert abs(pt.expectation(x[2], state, driven.with_time_steps(1 / 32)).compute(**options).value - right) < 1e-3


@pytest.mark.parametrize("unit", [1e-9, 1.0, 1e9])
def test_the_unit_of_time_makes_no_difference(unit):
    qubits = pt.Qubits(4)
    hamiltonian = sum(qubits.pauli_z[i] * qubits.pauli_z[i + 1] for i in range(3)) + 1.1 * sum(qubits.pauli_x)
    expectation = pt.expectation(qubits.pauli_z[1], qubits.all_zeros(), pt.time_evolution(hamiltonian / unit, unit))
    same = pt.expectation(qubits.pauli_z[1], qubits.all_zeros(), pt.time_evolution(hamiltonian, 1.0))
    assert expectation.compute().value == pytest.approx(same.compute().value, abs=1e-9)
    assert expectation.time_series().values == pytest.approx(same.time_series().values, abs=1e-9)
    in_tube = [problem.time_series(max_configurations=1000).values for problem in (expectation, same)]
    assert in_tube[0] == pytest.approx(in_tube[1], abs=1e-9)
    derivatives = [problem.compute().derivative(factor * sum(qubits.pauli_x)).value for problem, factor in ((expectation, 1 / unit), (same, 1.0))]
    assert derivatives[0] == pytest.approx(derivatives[1], abs=1e-9)


def test_a_coarse_time_step_is_not_compared_with_another_coarse_one():
    """With strong couplings, a step of 0.6 and half of it give similar values, and both are far from the right one."""
    qubits = pt.Qubits(pt.SquareLattice(3, 3))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    bonds = [(i, j) for i in range(9) for j in range(i) if max(abs(i // 3 - j // 3), abs(i % 3 - j % 3)) == 1]
    hamiltonian = 0.25 * sum(x[i] * x[j] + y[i] * y[j] + z[i] * z[j] for i, j in bonds)
    state = qubits.computational_basis_state("110001010")
    right = pt.expectation(z[4], state, pt.time_evolution(hamiltonian, 3.0, time_step=0.01)).compute(target_error=1).value
    automatic = pt.expectation(z[4], state, pt.time_evolution(hamiltonian, 3.0)).compute(target_error=0.01)
    assert abs(automatic.value - right) < automatic.estimated_error                # eight neighbours, so the usual step is too long
    strong = 17 * hamiltonian
    for time_step in (0.6, 0.5, 0.4):
        value = pt.expectation(z[4], state, pt.time_evolution(strong, 3.0, time_step)).compute(method="state_vector", target_error=0.03)
        fine = pt.expectation(z[4], state, pt.time_evolution(strong, 3.0, 0.005)).compute(method="state_vector", target_error=1)
        assert abs(value.value - fine.value) < value.estimated_error


def test_the_error_of_an_echo_does_not_vanish_by_accident():
    """There is a single time to look at. For some fields the change with half the time step passes through zero."""
    qubits = pt.Qubits(6)
    x, z = qubits.pauli_x, qubits.pauli_z
    for field in np.arange(0.4, 1.6, 0.05):
        hamiltonian = -1 * sum(z[i] * z[i + 1] for i in range(5)) - field * sum(x)
        result = pt.otoc(pt.time_evolution(hamiltonian, 1.6), x[4], z[1], qubits.all_zeros()).compute(target_error=0.01)
        fine = pt.otoc(pt.time_evolution(hamiltonian, 1.6, 0.01), x[4], z[1], qubits.all_zeros()).compute(target_error=0.01)
        assert abs(result.value - fine.value) < result.estimated_error + fine.estimated_error


def test_the_error_of_a_short_echo_does_not_vanish_by_accident():
    """The longest time step is the whole evolution, so there is nothing coarser to compare with, and one change alone can be small by accident."""
    qubits = pt.Qubits(5)
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    butterfly, measured = x[3].matrix(range(5)), z[1].matrix(range(5))
    for field in np.arange(0.4, 1.8, 0.2):
        hamiltonian = sum(x[i] * x[i + 1] + 0.4 * z[i] * z[i + 1] for i in range(4)) - field * sum(z) - 0.7 * sum(y)
        energies, vectors = np.linalg.eigh(hamiltonian.matrix(range(5)))
        for duration in np.arange(0.1, 0.5, 0.05):
            evolution = (vectors * np.exp(-1j * duration * energies)) @ vectors.conj().T
            exact = np.linalg.matrix_power(evolution.conj().T @ butterfly @ evolution @ measured, 4)[0, 0].real
            result = pt.otoc(pt.time_evolution(hamiltonian, duration), x[3], z[1], qubits.all_zeros(), order=2).compute(target_error=0.03)
            assert abs(result.value - exact) < result.estimated_error + 1e-9


def test_changes_that_do_not_follow_the_power_law():
    """The values rise and fall before they settle, as in a long echo. The error is not taken from such changes as if they fell regularly."""
    qubits = pt.Qubits(2)
    evolution = pt.time_evolution(qubits.pauli_x[0] + qubits.pauli_z[0] * qubits.pauli_z[1], 2.0)
    echo = pt.otoc(evolution, qubits.pauli_x[1], qubits.pauli_z[0], qubits.all_zeros()).evolution             # only its last time counts
    longest = echo.with_time_steps(time_step.LONGEST_AUTOMATIC_FACTOR)
    place = {len(longest.with_time_steps(0.5 ** k)): k + 1 for k in range(-1, 7)}

    def refined(values, target):
        return time_step.refine(echo, None, lambda finer, times: np.array([values[place[len(finer)]]]), target)

    values = [-0.313, -0.185, -0.243, -0.268, -0.2745, -0.2761, -0.2765, -0.2766]
    found = refined(values, 0.03)
    assert found.halvings > 1 and abs(found.values[-1] - values[-1]) < found.errors[-1] <= 0.03
    assert refined(values, 0.3).halvings == 1                                           # the changes are small enough for this target
    assert refined([0.4 * 0.25 ** k for k in range(8)], 0.06).halvings == 1             # a regular fall needs nothing more
