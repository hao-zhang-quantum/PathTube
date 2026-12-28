"""The averaging engine: worldlines, random signs in place of some of them, and random selection of configurations in two copies."""
import warnings

import numpy as np
import pytest
from exact import exact_expectation

import pathtube as pt
from pathtube.averaging import Averaging, KeptWorldlines, RandomSigns, parts_of_the_observable
from pathtube.random_selection import BYTES_PER_AMPLITUDE_OF_A_PIECE, TwoCopies, divide
from pathtube.worldlines import PAIRS, SWAP, Coupling, Worldlines, number_events


def random_unitary(generator, dimension):
    unitary, triangle = np.linalg.qr(generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension)))
    return unitary * (np.diag(triangle) / np.abs(np.diag(triangle)))


def random_circuit(generator, qubits, gates):
    """Gates of all kinds between any two qubits."""
    circuit = []
    for kind in generator.integers(0, 4, gates):
        first, second = (int(qubit) for qubit in generator.choice(qubits, 2, replace=False))
        circuit.append([lambda: pt.gates.unitary(random_unitary(generator, 2), first),
                        lambda: pt.gates.unitary(random_unitary(generator, 4), first, second),
                        lambda: pt.gates.iswap(first, second), lambda: pt.gates.controlled_not(first, second)][kind]())
    return pt.Circuit(circuit)


def bonds_of_layer(rows, columns, layer):
    """A quarter of the bonds of a square lattice, in turn."""
    for site in range(rows * columns):
        place, length, step = (site % columns, columns, 1) if layer % 2 == 0 else (site // columns, rows, columns)
        if place % 2 == layer // 2 % 2 and place + 1 < length:
            yield site, site + step


def lattice_circuit(rows, columns, layers, swap_angle, phase_angle, seed=1):
    generator, gates = np.random.default_rng(seed), []
    for layer in range(layers):
        gates += [pt.gates.rotation("XYZ"[generator.integers(3)], qubit, np.pi / 2) for qubit in range(rows * columns)]
        gates += [pt.gates.fermionic_simulation(*bond, swap_angle, phase_angle) for bond in bonds_of_layer(rows, columns, layer)]
    return pt.Circuit(gates)


def echo(rows=3, columns=4, layers=8, angles=(np.pi / 4, np.pi / 6), order=1, seed=1):
    qubits = pt.Qubits(rows * columns)
    return pt.otoc(lattice_circuit(rows, columns, layers, *angles, seed), qubits.pauli_x[rows * columns - 1], qubits.pauli_z[columns + 1],
                   qubits.all_zeros(), order=order)


def exact(expectation):
    return exact_expectation(expectation.observable, expectation.initial_state, expectation.evolution)


# ---- gates and worldlines ---------------------------------------------------------------------------------------------------------------


def test_every_gate_is_a_coupling_between_single_qubit_gates():
    generator = np.random.default_rng(0)
    gates = [random_unitary(generator, 4) for _ in range(50)] + [np.kron(random_unitary(generator, 2), random_unitary(generator, 2))]
    gates += [np.eye(4), SWAP, pt.gates.iswap(0, 1).matrix, pt.gates.controlled_not(0, 1).matrix, pt.gates.controlled_z(0, 1).matrix]
    gates += [pt.gates.fermionic_simulation(0, 1, swap, phase).matrix for swap in np.arange(5) * np.pi / 8 for phase in (0, 1e-6, 0.4, np.pi)]
    for gate in gates:
        coupling, interaction = Coupling(gate), np.eye(4)
        for angle, pair in zip(coupling.angles, PAIRS):
            interaction = interaction @ (np.cos(angle) * np.eye(4) + 1j * np.sin(angle) * pair)
        product = np.kron(*coupling.after) @ interaction @ np.kron(*coupling.before)
        if coupling.swaps:
            product = SWAP @ product
        assert abs(np.trace(product.conj().T @ gate)) / 4 == pytest.approx(1, abs=1e-10)              # equal up to a phase
        assert np.abs(coupling.angles).max() <= np.pi / 4 + 1e-9


def test_rounding_errors_and_phases_do_not_change_what_the_signs_do():
    generator = np.random.default_rng(1)
    gates = [pt.gates.iswap(0, 1).matrix, pt.gates.controlled_not(0, 1).matrix, pt.gates.controlled_z(0, 1).matrix, random_unitary(generator, 4)]
    gates += [pt.gates.fermionic_simulation(0, 1, swap, 0.4).matrix for swap in (0.3, np.pi / 4, np.pi / 2)]
    for gate in gates:
        noise = 1e-15 * (generator.normal(size=(4, 4)) + 1j * generator.normal(size=(4, 4)))
        first, second = Coupling(gate), Coupling(np.exp(0.7j) * gate + noise)
        for side, signs in ((0, (1, 1, -1)), (1, (-1, 1, 1)), (0, (-1, -1, 1))):
            assert abs(np.vdot(first.with_signs(side, signs), second.with_signs(side, signs))) / 2 == pytest.approx(1, abs=1e-9)


def test_swaps_move_the_worldlines_and_do_not_couple_them():
    swap = pt.gates.unitary(SWAP, 0, 1)
    circuit = pt.Circuit([pt.gates.hadamard(0), swap, pt.gates.unitary(SWAP, 1, 2), pt.gates.iswap(2, 3)])
    worldlines = pt.expectation(pt.Qubits(4).pauli_x[3], pt.Qubits(4).all_zeros(), circuit).worldlines()
    assert worldlines.paths[0] == [(0.0, 0), (2.0, 1), (3.0, 2), (4.0, 3)]
    assert worldlines.order[0] == 0
    assert worldlines.strengths == {(0, 3): pytest.approx(1)}


def test_a_gate_and_its_inverse_are_the_same_event_also_in_a_repeated_echo():
    for expectation in (echo(), echo(order=2)):
        worldlines = Worldlines(expectation)
        events = [gate.origin for gate, lines, _ in worldlines.pieces if len(lines) == 2]
        assert {abs(event) for event in events if event < 0} <= {event for event in events if event > 0}
    qubits = pt.Qubits(2)
    twice = pt.Circuit([pt.gates.controlled_z(0, 1), pt.gates.hadamard(0), pt.gates.hadamard(1)])
    worldlines = Worldlines(pt.expectation(qubits.pauli_x[0], qubits.all_zeros(), twice.then(twice)))
    assert len({gate.origin for gate, lines, _ in worldlines.pieces if len(lines) == 2}) == 2      # applied twice, never undone


def test_equal_gates_in_a_row_keep_their_partners_in_the_echo():
    qubits, turns = pt.Qubits(3), [pt.gates.rotation("Y", qubit, 1.0) for qubit in range(3)]
    circuit = pt.Circuit(turns + [pt.gates.controlled_z(0, 1) for _ in range(3)] + [pt.gates.hadamard(1), pt.gates.controlled_z(1, 2)])
    problem = pt.otoc(circuit, qubits.pauli_x[2], qubits.pauli_x[0], qubits.all_zeros())
    origins = [gate.origin for gate, lines, _ in Worldlines(problem).pieces if len(lines) == 2]
    assert len(origins) > 4 and set(origins) == {-origin for origin in origins}
    assert problem.compute(kept_worldlines=3).value == pytest.approx(exact(problem), abs=1e-12)


def test_only_inverse_gates_become_one_event():
    first, second = (pt.Circuit([pt.gates.fermionic_simulation(0, 1, angle, 0.0)]).gates[0] for angle in (0.3, 0.4))
    numbered, _ = number_events([first, second.changed(origin=-first.origin)])
    assert abs(numbered[0].origin) != abs(numbered[1].origin)
    numbered, _ = number_events([first, first.changed(matrix=first.matrix.conj().T, origin=-first.origin)])
    assert numbered[0].origin == -numbered[1].origin


def test_the_echo_survives_shorter_time_steps():
    qubits = pt.Qubits(pt.Chain(4))
    evolution = pt.time_evolution(sum(qubits.pauli_z[i] * qubits.pauli_z[i + 1] for i in range(3)) + sum(qubits.pauli_x), 1.0, time_step=0.25)
    finer = evolution.then(qubits.pauli_x[0]).then(evolution.adjoint()).with_time_steps(0.5)
    origins = {gate.origin for gate in finer.gates if len(gate.qubits) == 2}
    assert origins == {-origin for origin in origins}


def test_the_operators_in_an_echo_are_connected_through_kept_worldlines():
    for seed in range(6):
        worldlines = Worldlines(echo(layers=8, seed=seed))
        kept = KeptWorldlines(RandomSigns(worldlines), worldlines.connected)
        reduced, _ = kept.problem(pt.ExpectationValue, kept.signs.draw(0)).reduced()
        assert len(worldlines.first) == 2
        assert reduced.initial_state.number_of_qubits == len(worldlines.connected)        # otherwise the echo would cancel


# ---- random signs -----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_nothing_changes_if_all_worldlines_are_kept(seed):
    generator, qubits = np.random.default_rng(seed), pt.Qubits(6)
    circuit, other = random_circuit(generator, 6, 30), random_circuit(generator, 6, 8)
    start = pt.ProductState([random_unitary(generator, 2)[0] for _ in range(6)])
    observable = qubits.pauli_z[2] * qubits.pauli_x[4] + 0.3 * qubits.pauli_y[1] - 0.2
    for expectation in (pt.expectation(observable, start, circuit), pt.otoc(circuit, qubits.pauli_x[5], qubits.pauli_z[1], start),
                        pt.otoc(circuit, qubits.pauli_x[5], qubits.pauli_z[1], start, order=2),
                        pt.expectation(observable, start, circuit.adjoint().then(qubits.pauli_y[3]).then(circuit).then(other))):
        result = expectation.compute(method="averaging", kept_worldlines=6)
        assert result.value == pytest.approx(exact(expectation), abs=1e-10)
        assert result.estimated_error == 0


def test_the_signs_reproduce_a_partner_in_a_known_or_in_a_random_state():
    """The average over the signs is exact if the partner starts in an eigenstate of the coupling or is completely mixed, here by a Bell pair."""
    qubits, plus = pt.Qubits(4), np.array([1, 1]) / np.sqrt(2)
    coupling = pt.gates.unitary(pt.time_evolution(0.7 * pt.Qubits(2).pauli_z[0] * pt.Qubits(2).pauli_z[1], 1.0, 1.0).gates[0].matrix, 0, 1)
    start = pt.ProductState([plus, [1, 0], [1, 0], [1, 0]])
    bell_pair = [pt.gates.hadamard(1), pt.gates.controlled_not(1, 2)]
    for gates, value in (([coupling], np.cos(1.4)), (bell_pair + [coupling], np.cos(1.4))):
        engine = Averaging(pt.expectation(qubits.pauli_x[0], start, pt.Circuit(gates)), memory_limit=1e6)
        line = engine.worldlines.qubits.index(0)
        assert exact(pt.expectation(qubits.pauli_x[0], start, pt.Circuit(gates))) == pytest.approx(value)
        assert engine.values([line], 50).mean() == pytest.approx(value, abs=1e-12)
    engine = Averaging(pt.expectation(qubits.pauli_y[0], start, pt.Circuit(bell_pair + [coupling])), memory_limit=1e6)
    values = engine.values([engine.worldlines.qubits.index(0)], 4000)
    assert abs(values.mean()) < 4 * values.std() / 4000 ** 0.5 and values.std() == pytest.approx(np.sin(1.4), abs=0.01)


def test_the_bias_of_the_signs_does_not_drift_in_long_circuits():
    circuit = lattice_circuit(2, 3, 600, 0.3, 0.2)
    signs = RandomSigns(Worldlines(pt.expectation(pt.Qubits(6).pauli_z[2], pt.Qubits(6).all_zeros(), circuit)))
    assert np.isfinite(signs.means).all() and np.abs(signs.means).max() <= 1 + 1e-9


@pytest.mark.parametrize("angles, order", [((np.pi / 4, np.pi / 6), 1), ((np.pi / 2, 0.36), 2), ((0.5, 0.3), 1)])
def test_the_error_is_within_its_estimate(angles, order):
    for seed in range(4):
        problem = echo(angles=angles, order=order, seed=seed)
        result, value = problem.compute(method="averaging", target_error=0.03, kept_worldlines=10), exact(problem)
        assert abs(result.value - value) <= result.estimated_error + 1e-9
        assert len(result.kept_worldlines) <= 10


@pytest.mark.parametrize("seed, layers, flipped, measured", [(92, 7, 2, 8), (161, 7, 1, 11), (10009, 6, 4, 7)])
def test_worldlines_that_matter_only_together_are_noticed(seed, layers, flipped, measured):
    """Here no single worldline changes the value, and no pair does, but three of them do."""
    generator, qubits, gates = np.random.default_rng(seed), pt.Qubits(12), []
    for layer in range(layers):
        gates += [pt.gates.rotation("XYZ"[generator.integers(3)], qubit, np.pi / 2 if generator.random() < .7 else generator.uniform(0, np.pi))
                  for qubit in range(12)]
        gates += [pt.gates.controlled_z(*bond) for bond in bonds_of_layer(3, 4, layer)]
    problem = pt.otoc(pt.Circuit(gates), qubits.pauli_x[flipped], qubits.pauli_z[measured], qubits.all_zeros(), order=1 + seed % 2)
    engine = Averaging(problem, 1e9)
    kept = engine.worldlines.ranking[:max(4, len(engine.worldlines.connected))]
    assert engine.measure(kept).omitted + 1e-9 >= abs(engine.measure(kept).value - exact(problem)) > 0.5         # the largest Pauli strings show it
    engine.strings = 0.0, np.inf                                                                         # and it is found without them as well
    average = engine.measure(kept)
    assert average.bias + average.omitted < 1e-9
    engine.look_further(average)
    assert average.error + 1e-9 >= abs(average.value - exact(problem)) > 0.5
    result = problem.compute(method="averaging", target_error=0.01)
    assert result.converged and abs(result.value - exact(problem)) <= result.estimated_error + 1e-9


def test_worldlines_that_do_not_connect_the_echo_are_refused():
    problem = echo()
    worldlines = problem.worldlines()
    order, connected = worldlines.order, len(worldlines.connected)
    assert connected > 2
    with pytest.raises(ValueError, match="connect"):
        problem.compute(kept_worldlines=order[:2])
    in_order, reversed_order = (problem.compute(kept_worldlines=chosen) for chosen in (order[:8], order[:8][::-1]))
    assert in_order.value == reversed_order.value and in_order.estimated_error == reversed_order.estimated_error


def test_the_parts_of_an_observable_scatter_independently():
    """The same circuit on eight separate pairs of qubits: their mean scatters less than one of them."""
    qubits, gates = pt.Qubits(16), []
    for layer in range(3):
        gates += [pt.gates.rotation("XY"[layer % 2], qubit, 1.0) for qubit in range(16)]
        gates += [pt.gates.fermionic_simulation(2 * pair, 2 * pair + 1, 0.6, 0.3) for pair in range(8)]
    circuit = pt.Circuit(gates)
    mean, one = (pt.expectation(observable, qubits.all_zeros(), circuit) for observable in (sum(qubits.pauli_z[::2]) / 8, qubits.pauli_z[0]))
    signs = [Averaging(part, 1e9, seed=seed).signs.draw(0) for seed, part in enumerate(parts_of_the_observable(mean))]
    assert len(signs) == 8 and any((signs[0] != other).any() for other in signs[1:])
    several, single = (problem.compute(kept_worldlines=1, random_draws=64) for problem in (mean, one))
    assert several.statistical_error < 0.6 * single.statistical_error
    assert abs(several.value - exact(one)) <= 2 * several.estimated_error


def test_results_can_be_repeated_and_worldlines_chosen():
    problem = echo()
    order = problem.worldlines().order
    first, second = (problem.compute(method="averaging", kept_worldlines=order[:8], random_draws=20) for _ in range(2))
    assert first.value == second.value and first.random_draws == 20 and first.kept_worldlines == order[:8]
    assert first.statistical_error > 0 and first.estimated_error > first.statistical_error
    assert "8 worldlines kept, average over 20 random draws" in str(first)
    with pytest.raises(ValueError, match="missing"):
        problem.compute(kept_worldlines=order[2:8])
    with pytest.raises(ValueError, match="no meaning for path_tube"):
        problem.compute(method="path_tube", kept_worldlines=4)
    with pytest.raises(ValueError, match="use compute"):
        problem.time_series(method="averaging")
    with pytest.raises(ValueError, match="no derivatives"):
        first.derivative(pt.Qubits(12).pauli_z[0])
    with pytest.raises(ValueError, match="no path tube"):
        first.path_tube(1.0)
    assert problem.compute(kept_worldlines=np.array(order[:8]), random_draws=np.int64(20)).value == first.value
    for wrong in (0, -1, [], 2.5, "all"):
        with pytest.raises(ValueError, match="kept"):
            problem.compute(kept_worldlines=wrong)


def test_an_echo_that_is_not_built_with_the_adjoint_is_noticed():
    qubits = pt.Qubits(pt.Chain(6))
    hamiltonian = sum(qubits.pauli_z[i] * qubits.pauli_z[i + 1] for i in range(5)) + sum(qubits.pauli_x)
    forward, backward = (pt.time_evolution(hamiltonian, time, 0.1) for time in (0.8, -0.8))
    with pytest.warns(UserWarning, match="adjoint"):
        pt.expectation(qubits.pauli_z[0], qubits.all_zeros(), forward.then(qubits.pauli_x[3]).then(backward)).compute(kept_worldlines=4)
    twice = pt.Circuit([pt.gates.hadamard(0), pt.gates.hadamard(0), pt.gates.controlled_not(0, 1), pt.gates.rotation("X", 0, 0.3)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # two Hadamard gates in a row are no echo
        pt.expectation(qubits.pauli_z[0], qubits.all_zeros(), twice).compute(kept_worldlines=1)


def test_an_observable_with_several_terms():
    qubits, circuit = pt.Qubits(12), lattice_circuit(3, 4, 4, 0.5, 0.3)
    problem = pt.expectation(0.1 * sum(qubits.pauli_z[:4]) + 0.5, qubits.all_zeros(), circuit)
    result = problem.compute(method="averaging", target_error=0.02)
    assert abs(result.value - exact(problem)) <= result.estimated_error + 1e-9 and result.estimated_error <= 0.02


# ---- random selection in two copies -----------------------------------------------------------------------------------------------------


def test_the_pieces_hold_all_gates_in_their_order():
    gates = [(site, site + 1) for layer in range(4) for site in range(layer % 2, 9, 2)]
    pieces, left = divide(gates, 7), list(gates)
    assert len(pieces) == 2 and all(len(piece) <= 7 for piece in pieces)
    for piece in pieces:
        blocked, later = set(), []
        for gate in left:
            if not set(piece).issuperset(gate) or blocked.intersection(gate):
                blocked.update(gate)
                later.append(gate)
        left = later
    assert not left


@pytest.mark.parametrize("order", [1, 2])
def test_random_selection_is_right_on_average(order):
    problem, _ = echo(order=order).reduced()
    qubits = problem.initial_state.number_of_qubits
    copies = TwoCopies(BYTES_PER_AMPLITUDE_OF_A_PIECE * 2 ** (qubits - 2), configurations=400)
    values = np.array([copies.value(problem, np.random.default_rng(draw)) for draw in range(200)])
    assert len(copies.pieces) > 1 and values.std() > 0.01
    assert abs(values.mean() - exact(problem)) < 4 * values.std() / 200 ** 0.5
    assert values.std() < copies.scatter < 3 * values.std()


def test_random_selection_with_any_initial_state_and_several_terms():
    generator, qubits = np.random.default_rng(3), pt.Qubits(12)
    start = pt.ProductState([random_unitary(generator, 2)[0] for _ in range(10)] + [[0, 1], [1, 0]])
    problem = pt.expectation(qubits.pauli_z[5] * qubits.pauli_z[6] + 0.5 * qubits.pauli_x[1] + 0.25, start, lattice_circuit(3, 4, 5, 0.5, 0.3))
    copies = TwoCopies(BYTES_PER_AMPLITUDE_OF_A_PIECE * 2 ** 10, configurations=600)
    values = np.array([copies.value(problem, np.random.default_rng(draw)) for draw in range(200)])
    assert len(copies.pieces) > 1 and abs(values.mean() - exact(problem)) < 4 * values.std() / 200 ** 0.5


@pytest.mark.parametrize("configurations, order", [(4, 1), (30, 1), (4, 2)])
def test_copies_without_common_configurations_do_not_pass_as_exact(configurations, order):
    problem = echo(order=order)
    number = len(problem.worldlines())
    result = problem.compute(kept_worldlines=number, memory_limit=BYTES_PER_AMPLITUDE_OF_A_PIECE * 2 ** (number - 3), random_draws=4,
                             max_configurations=configurations)
    assert 0 < abs(result.value - exact(problem)) <= result.estimated_error + 1e-9


def test_no_more_draws_than_asked_for_if_all_worldlines_are_kept(monkeypatch):
    problem, calls, value = echo(), [], TwoCopies.value
    monkeypatch.setattr(TwoCopies, "value", lambda *arguments: calls.append(1) or value(*arguments))
    number = len(problem.worldlines())
    result = problem.compute(kept_worldlines=number, memory_limit=BYTES_PER_AMPLITUDE_OF_A_PIECE * 2 ** (number - 3), random_draws=3,
                             max_configurations=100)
    assert result.random_draws == len(calls) == 3


def test_a_trial_that_does_not_fit_into_memory_leaves_the_error_unknown():
    problem = echo()
    result = problem.compute(method="averaging", kept_worldlines=5, target_error=0.5, memory_limit=BYTES_PER_AMPLITUDE_OF_A_PIECE * 2 ** 5)
    assert result.estimated_error == np.inf and not result.converged


def test_more_worldlines_than_fit_into_memory():
    problem = echo()
    number = len(problem.worldlines())
    result = problem.compute(kept_worldlines=number, memory_limit=BYTES_PER_AMPLITUDE_OF_A_PIECE * 2 ** (number - 3), random_draws=30)
    assert result.statistical_error > 0 and abs(result.value - exact(problem)) < 2 * result.estimated_error
    with pytest.raises(ValueError, match="cannot be divided"):
        problem.compute(kept_worldlines=number, memory_limit=BYTES_PER_AMPLITUDE_OF_A_PIECE * 2 ** 4)
    with pytest.warns(UserWarning, match="not reached"):               # with a target, fewer worldlines are better than none
        result = problem.compute(method="averaging", target_error=1e-6, memory_limit=BYTES_PER_AMPLITUDE_OF_A_PIECE * 2 ** 4)
    assert abs(result.value - exact(problem)) <= result.estimated_error + 1e-9
