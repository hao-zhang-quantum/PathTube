"""The averaging engine: what the look at the Pauli strings must not miss, what counts as inserted into an echo, and the draws."""
import numpy as np
import pytest

import pathtube as pt
from pathtube import averaging
from pathtube.averaging import Averaging
from pathtube.pauli_strings import comes_back, value_and_error
from test_averaging import random_unitary
from test_far_signals import far_signal, kicked_chain


# ---- the look from the side of the observable ----------------------------------------------------------------------------------------------


def test_a_first_layer_of_single_qubit_gates_hides_nothing():
    """The gates turn every qubit into the state from which the observable becomes one string on all qubits."""
    generator, aligned = np.random.default_rng(3), far_signal(24, 0)
    turns = [random_unitary(generator, 2) for _ in range(24)]
    state = pt.Qubits(24).product_state([turn.conj().T @ state for turn, state in zip(turns, aligned.initial_state.single_qubit_states)])
    first = pt.Circuit([pt.gates.unitary(turn, qubit) for qubit, turn in enumerate(turns)])
    value, error = value_and_error(pt.expectation(aligned.observable, state, first.then(aligned.evolution)))
    assert abs(value) == pytest.approx(1) and error < 1e-6


def test_a_circuit_that_is_written_as_an_adjoint_is_no_echo():
    forward = far_signal(24, 0.05)
    undone = pt.Circuit([pt.gates.unitary(gate.matrix.conj().T, *gate.qubits) for gate in reversed(forward.evolution.gates)]).adjoint()
    pair = pt.gates.unitary(np.diag(np.exp([0.3j, 0, 0, 0.3j])), 0, 1)
    around = pt.Circuit([pair]).then(forward.evolution).then(pt.Circuit([pair]).adjoint())
    value, error = value_and_error(forward)
    assert error < 0.2 < 0.6 < abs(value)
    for evolution in (undone, around):                                       # a single coupling that is undone is no echo either
        other, its_error = value_and_error(pt.expectation(forward.observable, forward.initial_state, evolution))
        assert its_error < 0.3 < abs(other)


def test_what_comes_back_in_an_echo():
    circuit, flip = kicked_chain(6, 4, np.zeros((4, 6))), pt.Qubits(6).pauli_x[5]
    backwards, length = comes_back(circuit.then(circuit).then(flip).then(circuit.adjoint()).gates), len(circuit.gates)
    assert all(backwards[:2 * length]) and not any(backwards[2 * length:])                  # the last gate that is passed here closes the echo
    assert not any(comes_back(circuit.then(circuit).gates))


def test_a_change_of_the_basis_is_no_echo():
    """Between a layer of single-qubit gates and its inverse there is a whole circuit, and none of it was inserted into an echo."""
    generator, qubits = np.random.default_rng(0), pt.Qubits(12)
    circuit = pt.Circuit([pt.gates.unitary(random_unitary(generator, 4), a, a + 1) for layer in range(8) for a in range(layer % 2, 11, 2)])
    turn = pt.Circuit([pt.gates.hadamard(qubit) for qubit in range(12)])
    problem = pt.expectation(qubits.pauli_z[5], qubits.all_zeros(), turn.then(circuit).then(turn.adjoint()))
    assert len(problem.worldlines().connected) == 1
    result = problem.compute(method="averaging", target_error=0.1)
    assert abs(result.value - problem.compute(method="state_vector").value) <= result.estimated_error + 1e-9


def test_a_circuit_on_other_qubits_is_not_inserted_into_an_echo():
    generator, qubits = np.random.default_rng(1), pt.Qubits(12)

    def layers(first, last):
        bonds = [a for layer in range(4) for a in range(first + layer % 2, last, 2)]
        return pt.Circuit([pt.gates.unitary(random_unitary(generator, 4), a, a + 1) for a in bonds])

    echo, other, last = layers(0, 5), layers(6, 11), pt.gates.unitary(random_unitary(generator, 4), 5, 6)
    first = [pt.expectation(qubits.pauli_z[5], qubits.all_zeros(), evolution.then(last)).worldlines().first for evolution in (
        echo.then(qubits.pauli_x[2]).then(other).then(echo.adjoint()), echo.then(qubits.pauli_x[2]).then(echo.adjoint()).then(other))]
    assert sorted(first[0]) == sorted(first[1]) and len(first[0]) < 4


# ---- draws ---------------------------------------------------------------------------------------------------------------------------------


def scrambling_echo(seed, qubits=10, layers=6):
    generator, register = np.random.default_rng(seed), pt.Qubits(qubits)
    circuit = pt.Circuit([pt.gates.unitary(random_unitary(generator, 4), a, a + 1)
                          for layer in range(layers) for a in range(layer % 2, qubits - 1, 2)])
    return pt.otoc(circuit, register.pauli_x[qubits - 3], register.pauli_z[2], register.all_zeros())


def test_the_scatter_is_taken_from_all_draws_that_are_known():
    engine = Averaging(scrambling_echo(0), 1e9, random_draws=2)
    average = engine.fixed(engine.worldlines.order[:6])
    engine.draw_more(average, draws=2)
    known = engine.known[tuple(sorted(average.kept)), True]
    assert len(average.values) == 2 < len(known) and average.statistical_error >= 2 * np.std(known, ddof=1) / 2 ** 0.5 - 1e-12


def test_draws_are_limited_by_the_effort():
    engine = Averaging(scrambling_echo(1), 1e9)
    engine.grow(1e-9, 6)
    average = engine.measure(engine.worldlines.ranking[:6])
    engine.most_updates = engine.updates + 3.5 * 2 ** 6 * len(engine.worldlines.pieces)
    engine.draw_more(average, 1e-9)
    assert len(average.values) == averaging.DRAWS + 3 and engine.updates <= engine.most_updates
