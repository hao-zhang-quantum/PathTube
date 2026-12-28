"""The averaging engine on circuits in which the value depends on worldlines far away from the observable."""
from types import SimpleNamespace

import numpy as np
import pytest

import pathtube as pt
from pathtube import averaging, solver
from pathtube.averaging import Averaging
from pathtube.pauli_strings import largest_strings, value_and_error
from pathtube.random_selection import BYTES_PER_AMPLITUDE_OF_A_PIECE, TwoCopies
from pathtube.worldlines import inserted_numbers
from test_averaging import random_unitary


def kicked_chain(qubits, steps, angles):
    """Every bond is a Clifford gate; the angles of the rotations about Z decide how close the whole circuit is to one."""
    bond, gates = np.diag(np.exp(0.25j * np.pi * np.array([1, -1, -1, 1]))), []
    for step in range(steps):
        gates += [pt.gates.unitary(bond, qubit, qubit + 1) for qubit in range(qubits - 1)]
        gates += [pt.gates.unitary(pt.gates.rotation("X", 0, np.pi / 2).matrix @ pt.gates.rotation("Z", 0, angles[step, qubit]).matrix, qubit)
                  for qubit in range(qubits)]
    return pt.Circuit(gates)


def far_signal(qubits, angle):
    """The observable becomes one Pauli string on all qubits, and the initial state is aligned with it."""
    state = pt.Qubits(qubits).product_state([[1, 1]] * (qubits - 1) + [[1, 0]])
    return pt.expectation(pt.Qubits(qubits).pauli_z[0], state, kicked_chain(qubits, qubits - 1, np.full((qubits - 1, qubits), angle)))


def test_an_echo_that_is_followed_by_its_own_inverse():
    qubits, angles = pt.Qubits(12), np.random.default_rng(2).uniform(0.2, 1.2, (13, 12))
    circuit, flip, observable = kicked_chain(12, 13, angles), qubits.pauli_x[11], qubits.pauli_z[0]
    echo = circuit.then(flip).then(circuit.adjoint())
    twice = [pt.expectation(observable, qubits.all_zeros(), echo.then(observable).then(second)) for second in (echo, echo.adjoint())]
    exact = twice[0].compute(method="state_vector").value                    # the flip is its own inverse, so both are the same
    assert exact == pytest.approx(twice[1].compute(method="state_vector").value, abs=1e-10) and abs(exact) < 0.5
    for problem in twice:
        assert {0, 11} <= {problem.worldlines().qubits[line] for line in problem.worldlines().first}
        result = problem.compute(method="averaging", target_error=0.05)
        assert abs(result.value - exact) <= result.estimated_error + 1e-9


def test_what_is_inserted_into_an_echo():
    def inserted(numbers, qubits=(0, 1)):
        return inserted_numbers([SimpleNamespace(origin=number, qubits=qubits) for number in numbers])

    assert inserted([1, 2, 3, -2, -1]) == {3}
    assert inserted([1, 2, -2, -1, 3]) == set()
    assert inserted([1, 2, 3, -2, -1, 4, 1, 2, -3, -2, -1]) == {3, 4}        # 3 is undone, but not where it was inserted
    assert inserted([1, 2, 3, 4, -2, 5, -1]) == {3, 4, 5}
    assert inserted([1, 2, 3, -2, -1], (0,)) == set()                        # gates on one qubit do not spread anything that could come back
    generator, circuit = np.random.default_rng(0), list(range(1, 4000))
    many = 5000 + generator.permutation(300)
    assert inserted([*circuit, *many, *(-number for number in reversed(circuit))]) == set(many)


@pytest.mark.parametrize("angle", [0, 0.02, 0.1])
def test_a_signal_on_all_worldlines_is_noticed(angle, monkeypatch):
    monkeypatch.setattr(averaging, "MOST_WORLDLINES_AT_ONCE", 10)
    problem = far_signal(14, angle)
    result, exact = problem.compute(method="averaging", target_error=0.05, kept_worldlines=10), problem.compute(method="state_vector").value
    assert abs(result.value) < 0.05 < 0.6 < abs(exact) and not result.converged
    assert abs(result.value - exact) <= result.estimated_error + 1e-9


def test_a_signal_on_forty_worldlines_is_noticed():
    value, error = value_and_error(far_signal(40, 0))
    assert abs(value) == pytest.approx(1) and error < 1e-6
    engine = Averaging(far_signal(40, 0), 1e9)
    assert engine.measure(engine.worldlines.ranking[:4]).error > 0.99


def test_all_pauli_strings_together_are_exact():
    generator = np.random.default_rng(1)
    for number in (3, 4):
        qubits, gates = pt.Qubits(number), []
        for _ in range(14):
            pair = generator.choice(number, 2, replace=False).tolist()
            gates += [pt.gates.unitary(random_unitary(generator, 4), *pair), pt.gates.unitary(random_unitary(generator, 2), pair[0])]
        observable = 0.3 + 0.7 * qubits.pauli_x[0] * qubits.pauli_y[1] - 1.1 * qubits.pauli_z[2]
        state = qubits.product_state(generator.normal(size=(number, 2)) + 1j * generator.normal(size=(number, 2)))
        problem = pt.expectation(observable, state, pt.Circuit(gates))
        value, *errors = largest_strings(problem, 4 ** number)
        assert value == pytest.approx(problem.compute(method="state_vector").value, abs=1e-10) and max(errors) < 1e-6


def test_the_scatter_of_the_random_selection_is_bounded():
    """The state is c|0>|+...+> + s|1>|0...0>, and its second part, a single configuration that is often lost, interferes with all others."""
    tilt, qubits = 2 ** 4.5 / 128 / 2, pt.Qubits(13)
    controlled = np.kron(np.diag([0, 1]), np.eye(2)) + np.kron(np.diag([1, 0]), np.array([[1, 1], [1, -1]]) / 2 ** 0.5)
    gates = [pt.gates.controlled_not(5 + control, 1 + target) for control in range(4) for target in range(4)]        # these change nothing
    gates += [pt.gates.rotation_y(0, 2 * np.arcsin(tilt))] + [pt.gates.unitary(controlled, 0, qubit) for qubit in range(1, 5)]
    gates += [pt.gates.controlled_not(9 + control, 1 + control) for control in range(4)]                             # nor do these
    gates += [pt.gates.rotation_y(qubit, -np.pi / 4) for qubit in range(1, 5)]
    observable = qubits.pauli_x[0] * qubits.pauli_z[1] * qubits.pauli_z[2] * qubits.pauli_z[3] * qubits.pauli_z[4]
    problem = pt.expectation(observable, qubits.all_zeros(), pt.Circuit(gates)).reduced()[0]
    copies = TwoCopies(BYTES_PER_AMPLITUDE_OF_A_PIECE * 2 ** 9)
    values = np.array([copies.value(problem, np.random.default_rng(draw)) for draw in range(300)])
    assert len(copies.pieces) == 2 and values.std() <= 1.1 * copies.scatter
    assert abs(values.mean() - problem.compute(method="state_vector").value) < 4 * values.std() / 300 ** 0.5


def test_more_configurations_than_fit_into_memory():
    with pytest.warns(UserWarning, match="fit into memory_limit"):
        assert TwoCopies(BYTES_PER_AMPLITUDE_OF_A_PIECE * 2 ** 10, 1 << 20).configurations == 512


def test_worldlines_are_taken_from_both_sides():
    qubits = pt.Qubits(12)
    hamiltonian = -sum(qubits.pauli_z[i] * qubits.pauli_z[(i + 1) % 12] for i in range(12)) - 1.6 * sum(qubits.pauli_x)
    order = pt.otoc(pt.time_evolution(hamiltonian, 1.0, 0.25), qubits.pauli_x[1], qubits.pauli_z[0], qubits.all_zeros()).worldlines().order
    assert sorted(order[:6]) == [0, 1, 2, 3, 10, 11]


def test_an_observable_with_many_terms_is_given_up_early(monkeypatch):
    monkeypatch.setattr(solver, "UPDATES_ON_WORLDLINES", 1e4)
    generator, qubits = np.random.default_rng(0), pt.Qubits(12)
    gates = [pt.gates.unitary(random_unitary(generator, 4), a, (a + 1) % 12) for layer in range(8) for a in range(layer % 2, 12, 2)]
    problem = pt.expectation(sum(qubits.pauli_z) / 12, qubits.all_zeros(), pt.Circuit(gates))
    calculation = solver.Solver(problem, "auto", 1e-6, 1e9, 25, None, 4)
    assert calculation.on_worldlines(10) == (None, False)


def test_wrong_arguments_are_refused():
    qubits = pt.Qubits(4)
    problem = pt.expectation(qubits.pauli_z[0], qubits.all_zeros(), pt.Circuit([pt.gates.controlled_not(1, 0)]))
    for kept in ([0, 9], [0, -1], 2.5, "3", []):
        with pytest.raises(ValueError, match="worldline"):
            problem.compute(kept_worldlines=kept)
    assert problem.compute(kept_worldlines={0, 1}).value == problem.compute(kept_worldlines=[0, 1]).value == 1
    with pytest.raises(ValueError, match="integer"):
        problem.compute(random_draws=2.5)
    with pytest.raises(ValueError, match="normalized"):
        pt.ProductState([[1, 1]])
