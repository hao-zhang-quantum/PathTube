"""Situations in which a simulation could return a wrong number, or too small an error, without saying so."""
import tracemalloc

import numpy as np
import pytest
import random_problems
from exact import exact_expectation

import pathtube as pt
from pathtube import path_tube
from pathtube.windows import Graph, WindowFamilies


def exchange(qubits, bonds, strength=0.25):
    return strength * sum(pauli[i] * pauli[j] for pauli in (qubits.pauli_x, qubits.pauli_y, qubits.pauli_z) for i, j in bonds)


def finite_difference(value_at, step=1e-4):
    return (value_at(step) - value_at(-step)) / (2 * step)


# ---- linked clusters ------------------------------------------------------------------------------------------------------------------

def test_a_ring_needs_no_window_with_all_qubits():
    qubits = pt.Qubits(pt.Chain(18))
    ring = [(i, (i + 1) % 18) for i in range(18)]
    evolution = pt.time_evolution(exchange(qubits, ring), 0.5, time_step=0.1)
    expectation = pt.expectation(qubits.pauli_z[0], qubits.neel_state(), evolution)
    for options in (dict(), dict(method="path_tube"), dict(method="linked_clusters", largest_window=8)):
        assert expectation.compute(**options).value == pytest.approx(0.7700, abs=0.001), options          # state vector


def test_an_accidentally_small_change_does_not_stop_the_windows():
    qubits = pt.Qubits(pt.SquareLattice(2, 9))
    hamiltonian = -sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds) - 1.56 * sum(qubits.pauli_x)
    evolution = pt.time_evolution(hamiltonian, 0.63, time_step=0.1)
    result = pt.expectation(qubits.pauli_x[12], qubits.all_zeros(), evolution).compute(target_error=0.03, method="linked_clusters", largest_window=16)
    assert abs(result.value - 0.5891) < result.estimated_error


def test_the_matrices_of_a_path_tube_count_for_the_memory():
    """A long evolution has many steps, each with matrices of the size 256 x 256."""
    qubits = pt.Qubits(pt.Chain(32))
    evolution = pt.time_evolution(exchange(qubits, qubits.lattice.bonds), 2.0, time_step=0.05)
    problem = pt.expectation(qubits.pauli_z[16], qubits.neel_state(), evolution)
    tracemalloc.start()
    problem.compute(method="path_tube", max_configurations=256, memory_limit="400MB")
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert most < 400e6
    with pytest.warns(UserWarning, match="fit into memory_limit"):
        problem.compute(method="path_tube", max_configurations=256, memory_limit="100MB")


def test_window_derivative_refuses_a_missing_term():
    qubits = pt.Qubits(pt.SquareLattice(4, 5))
    evolution = pt.time_evolution(exchange(qubits, qubits.lattice.bonds), 0.1, time_step=0.1)
    result = pt.expectation(qubits.pauli_z[1, 1], qubits.neel_state(), evolution).compute(target_error=0.05, method="linked_clusters")
    with pytest.raises(ValueError, match=r"qubits \(0, 19\)"):
        result.derivative(qubits.pauli_z[0, 0] * qubits.pauli_z[3, 4])


# ---- evolutions -----------------------------------------------------------------------------------------------------------------------

def test_negative_duration_is_the_inverse():
    qubits = pt.Qubits(4)
    hamiltonian = exchange(qubits, [(0, 1), (1, 2), (2, 3)]) + 0.7 * sum(qubits.pauli_x)
    forward, backward = (pt.time_evolution(hamiltonian, duration, time_step=0.1) for duration in (1.0, -1.0))
    assert len(forward) == len(backward) and backward.duration == 1.0
    observable, state = qubits.pauli_y[2], qubits.neel_state()
    assert pt.expectation(observable, state, backward).compute().value == pytest.approx(
        exact_expectation(observable, state, forward.adjoint()), abs=1e-12)
    with pytest.raises(ValueError, match="time_step"):
        pt.time_evolution(hamiltonian, 1.0, time_step=-0.1)


def test_time_dependent_hamiltonians_are_checked_at_all_times():
    x, z = pt.Qubits(1).pauli_x, pt.Qubits(1).pauli_z
    with pytest.raises(ValueError, match="needs a time_step"):
        pt.time_evolution(lambda time: x[0] + time * z[0], 1.0)
    with pytest.raises(ValueError, match="Hermitian"):
        pt.time_evolution(lambda time: x[0] + 1j * time * z[0], 1.0, time_step=0.1)


def test_gates_must_be_in_order_of_time():
    first, second = pt.Circuit([pt.gates.hadamard(0)]), pt.Circuit([pt.gates.pauli_x(0), pt.gates.pauli_z(0)])
    with pytest.raises(ValueError, match="first.then"):
        pt.Evolution(second.gates + first.gates)
    assert len(first.then(second).then(pt.gates.pauli_y(0))) == 4


# ---- derivatives ----------------------------------------------------------------------------------------------------------------------

def test_derivative_of_an_echo_with_the_opposite_hamiltonian():
    qubits = pt.Qubits(1)
    x, y = qubits.pauli_x[0], qubits.pauli_y[0]

    def value(strength):
        evolution = pt.time_evolution(x + strength * x, 1.0).then(pt.time_evolution(-1 * x + strength * x, 1.0))
        return pt.expectation(y, qubits.all_zeros(), evolution)

    assert value(0).compute().derivative(x).value == pytest.approx(finite_difference(lambda s: value(s).compute().value), abs=1e-6)


def test_derivative_with_a_term_that_is_switched_off():
    qubits = pt.Qubits(2)
    coupling = qubits.pauli_z[0] * qubits.pauli_z[1]

    def value(strength):
        def hamiltonian(time):
            return 0.7 * qubits.pauli_x[0] + 0.4 * qubits.pauli_x[1] + ((time < 0.5) + strength) * coupling
        return pt.expectation(qubits.pauli_z[0], qubits.all_zeros(), pt.time_evolution(hamiltonian, 1.0, time_step=0.05))

    assert value(0).compute().derivative(coupling).value == pytest.approx(finite_difference(lambda s: value(s).compute().value), abs=1e-6)


def test_derivative_when_the_state_needs_one_configuration():
    """Three qubits share one moving frame, so that the state is exact with one configuration, but its change is not."""
    qubits = pt.Qubits(pt.Chain(3))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = 0.8 * (x[0] * x[1] + y[0] * y[1] + z[1] * z[2]) + 0.5 * sum(x) + 0.3 * sum(z)
    state = qubits.product_state([[1, 0.4j], [0.6, 1], [1, -0.7]])
    expectation = pt.expectation(y[0] * z[2], state, pt.time_evolution(hamiltonian, 1.0, time_step=0.05))
    exact = expectation.compute(method="state_vector").derivative(x[0] * x[1])
    for configurations in (4, 16, 64):
        derivative = expectation.compute(method="path_tube", max_configurations=configurations).derivative(x[0] * x[1])
        assert derivative.value == pytest.approx(exact.value, abs=1e-9)
        assert derivative.estimated_error == pytest.approx(exact.estimated_error, abs=1e-9)          # that of the time step alone


def test_derivative_with_a_change_that_reaches_more_qubits():
    """Z0 is conserved, so its value needs a single qubit. A field X0 brings the others in, and most of their state is discarded."""
    qubits = pt.Qubits(pt.Chain(11))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    exchange_terms = sum(p[i] * p[i + 1] for p in (x, y, z) for i in range(1, 10))
    hamiltonian = z[0] * z[1] + 0.3 * z[0] + exchange_terms + sum(0.7 * x[i] + 0.4 * z[i] for i in range(1, 11))
    state = qubits.product_state([[1, 0.6]] + [[1, 0] if i % 2 else [0, 1] for i in range(1, 11)])
    expectation = pt.expectation(z[0], state, pt.time_evolution(hamiltonian, 1.5, time_step=0.1))
    exact = expectation.compute(method="state_vector").derivative(x[0]).value
    for configurations in (256, 4096):
        derivative = expectation.compute(max_configurations=configurations).derivative(x[0])
        assert abs(derivative.value - exact) < derivative.estimated_error + 0.005    # the two methods divide the time step differently


@pytest.mark.parametrize("classical", [False, True])
def test_derivative_keeps_the_order_of_the_time_steps(classical):
    """The gates of diagonal terms can be rearranged and left out, but not if the perturbation adds a term that is not diagonal."""
    qubits = pt.Qubits(pt.Chain(7))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = 1.1 * sum(z[i] * z[i + 1] for i in range(6)) + 0.3 * z[2]
    if not classical:
        hamiltonian = hamiltonian + sum(p[i] * p[i + 1] for p in (x, y) for i in range(3, 6)) + sum(0.7 * x[i] for i in range(3, 7))
    observable = x[1] * y[2] if classical else z[2]
    state = qubits.product_state([[1, 0.6], [1, 0.3j], [1, 0.5], [0.2, 1], [1, 0], [0, 1], [1, 1]])

    def expectation(strength, time_step=0.1):
        return pt.expectation(observable, state, pt.time_evolution(hamiltonian + strength * x[2], 1.0, time_step=time_step, order=4))

    exact = finite_difference(lambda strength: expectation(strength, 0.02).compute(method="state_vector").value)
    for method in ("state_vector", "linked_clusters", "path_tube"):
        assert expectation(0).compute(method=method).derivative(x[2]).value == pytest.approx(exact, abs=1e-4)


def test_time_step_error_when_a_coupling_changes_its_sign():
    """On a few qubits the error can be measured although part of the evolution is undone."""
    qubits = pt.Qubits(pt.Chain(5))
    fields = sum(qubits.pauli_x)
    one, two = (pt.time_evolution(sign * exchange(qubits, qubits.lattice.bonds) + fields, 0.5, time_step=0.1) for sign in (1, -1))
    result = pt.expectation(qubits.pauli_z[2], qubits.neel_state(), one.then(two)).compute(method="path_tube", target_error=0.05)
    finer = [pt.time_evolution(sign * exchange(qubits, qubits.lattice.bonds) + fields, 0.5, time_step=0.01, order=4) for sign in (1, -1)]
    exact = exact_expectation(qubits.pauli_z[2], qubits.neel_state(), finer[0].then(finer[1]))
    assert result.converged and abs(result.value - exact) < result.estimated_error + 1e-6


def test_derivative_when_only_the_observable_needs_many_configurations():
    """One flipped spin needs few configurations, but this observable carried back does not."""
    qubits = pt.Qubits(16)
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hopping, coupling = 0, x[6] * x[7] + y[6] * y[7]
    for i in range(15):
        hopping = hopping + 0.5 * (x[i] * x[i + 1] + y[i] * y[i + 1]) + 0.3 * z[i] * z[i + 1]
    observable = 0.25
    for i in (1, 3, 6, 8, 11, 13):
        observable = observable * (1 + x[i])
    state = qubits.computational_basis_state([int(i == 7) for i in range(16)])
    expectation = pt.expectation(observable, state, pt.time_evolution(hopping, 2.0, time_step=0.2))
    exact = expectation.compute(method="state_vector").derivative(coupling)
    for configurations in (256, 2048):
        derivative = expectation.compute(max_configurations=configurations).derivative(coupling)
        assert derivative.value == pytest.approx(exact.value, abs=1e-9)
        assert derivative.estimated_error == pytest.approx(exact.estimated_error, abs=1e-9)          # that of the time step alone
    chain = pt.Qubits(12)
    coupling = sum(chain.pauli_z[i] * chain.pauli_z[i + 1] for i in range(11))
    evolution = pt.time_evolution(coupling + sum(chain.pauli_x) + 0.5 * sum(chain.pauli_z), 1.0, time_step=0.1)
    rough = pt.expectation(chain.pauli_z[5], chain.all_zeros(), evolution).compute(max_configurations=4)
    assert rough.derivative(coupling).estimated_error > 0.01


def test_derivative_needs_a_hermitian_operator():
    qubits = pt.Qubits(1)
    result = pt.expectation(qubits.pauli_z[0], qubits.all_zeros(), pt.time_evolution(qubits.pauli_x[0], 1.0)).compute()
    for wrong in (2.0, 1j * qubits.pauli_x[0]):
        with pytest.raises(ValueError, match="Hermitian"):
            result.derivative(wrong)


# ---- error estimates and observables --------------------------------------------------------------------------------------------------

def test_a_false_plateau_is_not_convergence():
    qubits = pt.Qubits(pt.SquareLattice(4, 4))
    evolution = pt.time_evolution(exchange(qubits, qubits.lattice.bonds), 3.6751332113354716, time_step=0.1)
    result = pt.expectation(qubits.pauli_z[10], qubits.neel_state(), evolution).compute(target_error=0.02)
    assert not result.converged or abs(result.value - (-0.0989)) < 0.02              # state vector


def test_a_constant_in_the_observable_changes_nothing():
    qubits = pt.Qubits(12)
    hamiltonian = exchange(qubits, [(i, i + 1) for i in range(11)]) + 0.4 * sum(qubits.pauli_x)
    evolution = pt.time_evolution(hamiltonian, 2.0, time_step=0.1)
    plain, shifted = (pt.expectation(qubits.pauli_z[5] + constant, qubits.neel_state(), evolution).compute(max_configurations=200)
                      for constant in (0, 100))
    assert shifted.value - 100 == pytest.approx(plain.value, abs=1e-10)
    assert shifted.estimated_error == pytest.approx(plain.estimated_error, abs=1e-10)
    contributions = [result.path_tube(1.0).contributions.sum() for result in (plain, shifted)]
    assert contributions[0] == pytest.approx(contributions[1], abs=1e-10)
    series = pt.expectation(qubits.pauli_z[5] + 100, qubits.neel_state(), evolution).time_series(max_configurations=200.0)
    assert series.values[0] == pytest.approx(99.0)


def test_observables_without_operators():
    qubits = pt.Qubits(3)
    evolution = pt.time_evolution(sum(qubits.pauli_x), 1.0)
    for observable, value in ((qubits.pauli_z[0] - qubits.pauli_z[0], 0.0), (pt.Operator({(): 2.5}), 2.5)):
        expectation = pt.expectation(observable, qubits.all_zeros(), evolution)
        for method in ("auto", "path_tube"):
            result = expectation.compute(method=method)
            assert result.value == value and result.estimated_error == 0
        assert result.path_tube(0.5).contributions.sum() == 0
        assert np.all(expectation.time_series().values == value)


def test_a_long_pauli_string_stays_within_memory():
    qubits = pt.Qubits(24)
    evolution = pt.time_evolution(exchange(qubits, [(i, i + 1) for i in range(23)]), 0.5, time_step=0.1)
    parity = 1
    for i in range(24):
        parity = parity * qubits.pauli_z[i]
    assert pt.expectation(parity, qubits.neel_state(), evolution).compute(max_configurations=500).value == pytest.approx(1.0, abs=1e-6)


# ---- input ----------------------------------------------------------------------------------------------------------------------------

def test_input_that_makes_no_sense_is_refused():
    qubits = pt.Qubits(2)
    expectation = pt.expectation(qubits.pauli_z[0], qubits.all_zeros(), pt.time_evolution(qubits.pauli_x[0], 1.0))
    for wrong in (lambda: qubits.computational_basis_state("02"), lambda: qubits.product_state([[0, 0], [1, 0]]),
                  lambda: pt.gates.pauli_x(-1), lambda: pt.gates.unitary(np.full((2, 2), np.nan), 0), lambda: float("nan") * qubits.pauli_z[0],
                  lambda: expectation.compute(max_configurations=3), lambda: expectation.time_series(0), lambda: expectation.compute(-1),
                  lambda: expectation.compute(method="exact"), lambda: expectation.compute(max_configurations=100, method="state_vector"),
                  lambda: expectation.compute(method="path_tube", qubits_per_group=8),
                  lambda: pt.otoc(pt.Circuit([]), qubits.pauli_x[0], qubits.pauli_z[1], qubits.all_zeros(), order=0)):
        with pytest.raises(ValueError):
            wrong()
    with pytest.raises(TypeError, match="Circuit"):
        pt.expectation(qubits.pauli_z[0], qubits.all_zeros(), [pt.gates.pauli_x(0)])
    flipped = qubits.computational_basis_state(np.array([False, True]))
    assert [abs(state[1]) for state in flipped.single_qubit_states] == [0, 1]


def test_an_evolution_can_take_no_time():
    qubits = pt.Qubits(4)
    hamiltonian = sum(qubits.pauli_x) + sum(qubits.pauli_z[i] * qubits.pauli_z[i + 1] for i in range(3))
    nothing = pt.time_evolution(hamiltonian, 0)
    expectation = pt.expectation(qubits.pauli_z[1], qubits.all_zeros(), nothing)
    assert expectation.compute().value == pytest.approx(1) and list(expectation.time_series().values) == pytest.approx([1])
    evolution = pt.time_evolution(hamiltonian, 0.5, time_step=0.1)
    values = [pt.expectation(qubits.pauli_z[1], qubits.all_zeros(), e).compute(target_error=0.1).value for e in (evolution, evolution.then(nothing))]
    assert values[0] == pytest.approx(values[1], abs=1e-12)


def test_couplings_without_strength_let_the_windows_grow():
    pairs = [(site, site + 1) for site in range(9)]
    for strength in (0.0, 1e-300, 1.0):
        sizes = [WindowFamilies(Graph(dict.fromkeys(pairs, strength)), [1 << 4], most).sizes for most in (6, 10)]
        assert sizes[0][-1] == 6 and sizes[1][-1] == 10


def test_rounding_does_not_disturb_the_order_of_time():
    qubits = pt.Qubits(4)
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = 1.3 * sum(z[i] * z[i + 1] for i in range(3)) + 0.8 * sum(x)
    for duration in np.arange(1, 60) * 0.1:
        for time_step in (None, 0.1):
            evolution = pt.time_evolution(hamiltonian, float(duration), time_step)
            assert evolution.gates[-1].time == evolution.duration
            assert np.diff(sorted({gate.time for gate in evolution.then(x[0]).then(evolution.adjoint()).gates})).min() > 1e-6
    assert pt.otoc(pt.time_evolution(hamiltonian, 3.7, 0.1), x[0], z[3], qubits.all_zeros()).compute(target_error=0.1).converged


def test_an_inserted_operator_keeps_its_time_in_the_adjoint():
    qubits = pt.Qubits(3)
    evolution = pt.time_evolution(sum(qubits.pauli_x), 1.0, time_step=0.25).then(qubits.pauli_x[0]).adjoint()
    series = pt.expectation(qubits.pauli_z[0], qubits.all_zeros(), evolution).time_series(target_error=0.1)
    assert len(series.times) == 5 and series.values == pytest.approx(-np.cos(2 * series.times))


def test_the_path_tube_is_not_asked_when_only_the_time_step_is_too_long():
    qubits = pt.Qubits(pt.SquareLattice(6, 6))
    hamiltonian = sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds) + sum(qubits.pauli_x)
    evolution = pt.time_evolution(hamiltonian, 0.2, time_step=0.1)
    with pytest.warns(UserWarning, match="time step"):
        result = pt.expectation(qubits.pauli_z[2, 2], qubits.all_zeros(), evolution).compute(target_error=2e-4)
    assert result.converged is False and result.window_error < 1e-4 < result.time_step_error and result.truncation_error == 0


def test_fewer_configurations_than_wanted_are_announced():
    qubits = pt.Qubits(pt.SquareLattice(4, 4))
    hamiltonian = sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds) + sum(qubits.pauli_x)
    evolution = pt.time_evolution(hamiltonian, 0.5, time_step=0.1)
    with pytest.warns(UserWarning, match="fit into memory_limit"):
        result = pt.expectation(qubits.pauli_z[5], qubits.all_zeros(), evolution).compute(max_configurations=10 ** 6, memory_limit="5MB")
    assert result.max_configurations < 10 ** 6
    result = pt.expectation(qubits.pauli_z[5], qubits.all_zeros(), evolution).compute(max_configurations=4)
    assert np.isfinite(result.derivative(sum(qubits.pauli_x)).value)


def test_a_term_far_from_the_observable_is_not_said_to_have_no_effect():
    """No window holds both of them, so the windows give zero. The evolution is long enough for the term to matter."""
    qubits = pt.Qubits(pt.SquareLattice(3, 5))
    bonds = qubits.lattice.bonds
    x, z = qubits.pauli_x, qubits.pauli_z
    term = z[13] * z[14]
    expectation = pt.expectation(z[0], qubits.all_zeros(), pt.time_evolution(exchange(qubits, bonds) + 0.5 * sum(x), 4.0, time_step=0.2))
    assert abs(expectation.compute(target_error=1).derivative(term).value) > 0.01
    windows = expectation.compute(method="linked_clusters", largest_window=9, target_error=10)
    with pytest.warns(UserWarning, match="too small for the derivative"):
        assert windows.derivative(term).estimated_error == np.inf
    assert np.isfinite(windows.derivative(z[0] * z[1]).estimated_error)
    short = pt.expectation(z[0], qubits.all_zeros(), pt.time_evolution(exchange(qubits, bonds) + 0.5 * sum(x), 0.1, time_step=0.1))
    assert short.compute(method="linked_clusters", largest_window=9, target_error=1).derivative(term) == pt.result.Derivative(0.0, 0.0)


def test_a_first_attempt_leaves_out_a_run_without_a_chance(monkeypatch):
    """Only the first attempt, and only if the error cannot fall below the target: the values and the verdicts stay the same."""
    qubits, sizes, run_once = pt.Qubits(pt.SquareLattice(5, 5)), [], path_tube.run_once
    monkeypatch.setattr(path_tube, "run_once", lambda problem, plan, size, selection: sizes.append(size) or run_once(problem, plan, size, selection))
    ising = sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds) + 3 * sum(qubits.pauli_x)

    def attempts(duration, target, **options):
        sizes.clear()
        expectation = pt.expectation(qubits.pauli_z[2, 2], qubits.all_zeros(), pt.time_evolution(ising, duration, time_step=0.05))
        plan = expectation.simulation_plan(4)
        found = path_tube.converge(expectation, plan, target, 1024, "path_tube", **options)
        return sizes[:], found.history[-1]

    whole, first = attempts(0.6, 0.001), attempts(0.6, 0.001, is_first_attempt=True)
    assert whole[0] == [64, 256, 1024] and first[0] == [64, 256] and whole[1][2] > 0.001
    assert attempts(0.1, 0.01) == attempts(0.1, 0.01, is_first_attempt=True)


def test_a_path_tube_that_contradicts_windows_has_not_converged():
    """A chain in a random field: the kept configurations agree with each other, but the discarded ones change the value by 0.1."""
    problems = random_problems.solve(("free_fermions", 8001469))
    assert all(abs(row["value"] - row["exact"]) <= row["target"] for row in problems if row["converged"])


def test_a_long_product_that_is_shortened_although_nothing_is_discarded():
    """The state fits into the path tube exactly, and the only error comes from the observable."""
    qubits, product = pt.Qubits(pt.Chain(30)), 1.0
    for i in range(30):
        product = product * qubits.pauli_z[i]
    result = pt.expectation(product, qubits.all_zeros(), pt.time_evolution(sum(qubits.pauli_x), 0.1)).compute()
    assert result.value == pytest.approx(np.cos(0.2) ** 30, abs=1e-4)
