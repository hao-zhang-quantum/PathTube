"""A value that no longer changes with the window can still be wrong. Every case here has windows that agree with each other and not with the
lattice, and the reason must be recognized."""
import numpy as np
import pytest
from reference import few_flips
from test_linked_cluster import heisenberg

import pathtube as pt
from pathtube.compiler import undoes_itself
from pathtube.linked_cluster import WindowProblems, window_families

pytestmark = pytest.mark.filterwarnings("ignore:the target")


def assert_right(expectation, largest_window):
    result, right = expectation.compute(method="linked_clusters", largest_window=largest_window), expectation.compute(method="state_vector").value
    assert 1e-9 < abs(result.value - right) < min(0.01, result.estimated_error)


def exchange(qubits, i, j, strength):
    return strength * sum(pauli[i] * pauli[j] for pauli in (qubits.pauli_x, qubits.pauli_y, qubits.pauli_z))


def assert_not_fooled(expectation, largest_window, target_error=0.01, right=None, at_least=0.7):
    """The windows are too small for the target, and must say so. The difference to the right value shows that the case is a real one."""
    result = expectation.compute(method="linked_clusters", largest_window=largest_window, target_error=target_error)
    right = expectation.compute(method="state_vector", target_error=target_error / 2).value if right is None else right
    assert abs(result.value - right) > target_error
    assert not result.converged and result.window_error > at_least * abs(result.value - right)


def test_the_numbering_of_the_qubits_does_not_matter():
    """A ladder with three legs, numbered along the rungs, and couplings to the next neighbour but one: the windows follow the couplings."""
    qubits = pt.Qubits(pt.Chain(18))
    hamiltonian = sum(exchange(qubits, i, i + 3, 0.25) for i in range(15)) + sum(exchange(qubits, i, i + 1, 0.02) for i in range(17) if i % 3 < 2)
    state = qubits.computational_basis_state([i // 3 % 2 for i in range(18)])
    assert_right(pt.expectation(qubits.pauli_z[9], state, pt.time_evolution(hamiltonian, 1.5)), 9)
    lattice = pt.SquareLattice(4, 6)
    qubits = pt.Qubits(lattice)
    bonds = [((r, c), (r, c + 2)) for r in range(4) for c in range(4)] + [((r, c), (r + 2, c)) for r in range(2) for c in range(6)]
    hamiltonian = (sum(exchange(qubits, i, j, 0.01) for i, j in lattice.bonds)
                   + sum(exchange(qubits, lattice.site(*i), lattice.site(*j), 0.25) for i, j in bonds))
    state = qubits.computational_basis_state([(r // 2 + c // 2) % 2 for r in range(4) for c in range(6)])
    assert_right(pt.expectation(qubits.pauli_z[1, 2], state, pt.time_evolution(hamiltonian, 1.0)), 12)


def test_a_qubit_with_more_partners_than_fit_into_a_window():
    """The windows of a chain cannot grow past a qubit with sixteen others around it, so they stop changing."""
    qubits = pt.Qubits(20)
    x, z = qubits.pauli_x, qubits.pauli_z
    pairs = [(0, 1), (1, 2), (2, 3)] + [(3, i) for i in range(4, 20)]
    evolution = pt.time_evolution(sum(z[i] * z[j] for i, j in pairs) + 0.9 * sum(x), 2.0, time_step=0.1)
    for site in (1, 3):
        assert_not_fooled(pt.expectation(x[site], qubits.all_zeros(), evolution), 16)
    with pytest.raises(ValueError, match="coupled to it"):
        pt.expectation(x[3] * x[4] * x[5] * x[6], qubits.all_zeros(), evolution).compute(method="linked_clusters", largest_window=3)


@pytest.mark.parametrize("field", [False, True])
def test_a_spin_wave_from_a_distance(field):
    """X is zero by symmetry in every window that does not hold the tilted qubit, or the field that acts on one qubit only."""
    qubits = pt.Qubits(pt.Chain(16))
    hamiltonian, states = heisenberg(qubits), [np.array(state) for state in qubits.all_zeros().single_qubit_states]
    if field:
        hamiltonian = hamiltonian + 0.5 * qubits.pauli_x[10]
    else:
        states[10] = np.array([1, 1])
    assert_not_fooled(pt.expectation(qubits.pauli_x[3], qubits.product_state(states), pt.time_evolution(hamiltonian, 8.0)), 7)


@pytest.mark.parametrize("anisotropy, duration, flips, target", [(-1, 9.5, (17, 20), 0.03), (-0.5, 8.5, (17, 18), 0.03)])
def test_flipped_spins_that_arrive_at_the_end_of_a_chain(anisotropy, duration, flips, target):
    """All spins point up in every window that does not hold the flipped ones, so nothing happens there. A mean field of the surroundings would not
    change this, because the spins outside enter by an exchange, and it would hide from the second state how much can arrive."""
    sites = 30
    qubits = pt.Qubits(pt.Chain(sites))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = 0.5 * sum(x[i] * x[i + 1] + y[i] * y[i + 1] + anisotropy * z[i] * z[i + 1] for i in range(sites - 1))
    state = [int(site in flips) for site in range(sites)]
    right = few_flips(sites, [(i, i + 1) for i in range(sites - 1)], 0.5, 0.5 * anisotropy, state, duration, (0, 1))
    result = pt.expectation(z[0] * z[1], qubits.computational_basis_state(state), pt.time_evolution(hamiltonian, duration)).compute(
        method="linked_clusters", target_error=target, largest_window=16)
    assert abs(result.value - right) > 0.2 and not result.converged and result.estimated_error > 3 * target


def test_two_species_on_one_chain():
    """Ones hop by two sites, so a checkerboard of ones and zeros is at rest as well."""
    qubits = pt.Qubits(pt.Chain(18))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = 0.5 * sum(x[i] * x[i + 2] + y[i] * y[i + 2] for i in range(16)) + sum(z[i] * z[i + 1] for i in range(0, 17, 2))
    state = qubits.computational_basis_state([int(i >= 12) for i in range(18)])
    assert_not_fooled(pt.expectation(z[6], state, pt.time_evolution(hamiltonian, 3.0)), 7)


def kicked_echo(qubits, backward, duration=3.0, far=8):
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = -sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - 1.05 * sum(x) - 0.5 * sum(z)
    if backward == "one function of time":
        def protocol(time):
            return hamiltonian if time < duration else np.pi / 2 * x[far] if time < duration + 1 else -1 * hamiltonian
        return pt.time_evolution(protocol, 2 * duration + 1, time_step=0.1)
    kick = pt.time_evolution(x[far], np.pi / 2)
    back = {"opposite Hamiltonian": lambda: pt.time_evolution(-1 * hamiltonian, duration),
            "slightly shorter": lambda: pt.time_evolution(hamiltonian, -0.99 * duration),
            "slightly different": lambda: pt.time_evolution(-1 * hamiltonian + 0.001 * sum(x), duration)}[backward]()
    return pt.time_evolution(hamiltonian, duration).then(kick).then(back)


@pytest.mark.parametrize("backward", ["opposite Hamiltonian", "slightly shorter", "slightly different", "one function of time"])
def test_echoes_are_recognized_however_they_are_written(backward):
    qubits = pt.Qubits(pt.Chain(14))
    expectation = pt.expectation(qubits.pauli_z[2], qubits.all_zeros(), kicked_echo(qubits, backward))
    assert undoes_itself(expectation.evolution.gates)
    with pytest.raises(ValueError, match="echo"):
        expectation.compute(method="linked_clusters")
    assert expectation.compute(target_error=0.05).method().startswith("complete state vector")


def test_evolutions_that_do_not_go_back_are_no_echoes():
    qubits = pt.Qubits(pt.Chain(6))
    ising = sum(qubits.pauli_z[i] * qubits.pauli_z[i + 1] for i in range(5))
    for order in (2, 4):                     # a formula of fourth order has steps backwards
        assert not undoes_itself(pt.time_evolution(ising + sum(qubits.pauli_x), 1.0, 0.1, order).gates)
    ramp = pt.time_evolution(lambda time: time * ising + (1 - 2 * time) * sum(qubits.pauli_x), 1.0, 0.1)
    assert not undoes_itself(ramp.gates)
    assert not undoes_itself(pt.time_evolution(ising, 1.0).then(pt.time_evolution(heisenberg(qubits), 1.0)).gates)


def test_an_echo_made_with_pulses():
    """On a bipartite lattice, Z on every second qubit turns the exchange in the plane into its negative, and no coupling changes its sign."""
    qubits = pt.Qubits(pt.Chain(14))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    forward = pt.time_evolution(0.5 * sum(x[i] * x[i + 1] + y[i] * y[i + 1] for i in range(13)), 3.0)
    pulse = pt.time_evolution(sum(z[i] for i in range(0, 14, 2)), np.pi / 2)
    expectation = pt.expectation(z[3], qubits.neel_state(), forward.then(pt.time_evolution(x[10], np.pi / 2)).then(pulse).then(forward))
    assert not undoes_itself(expectation.evolution.gates)
    assert_not_fooled(expectation, 7)
    result = expectation.compute(method="linked_clusters", largest_window=7, target_error=0.01)
    exchange = x[3] * x[4] + y[3] * y[4]
    right = result._expectation.compute(method="state_vector").derivative(exchange).value
    assert abs(right) > 0.01 and abs(result.derivative(exchange).value - right) < result.derivative(exchange).estimated_error


def test_the_derivative_knows_of_terms_that_share_no_window_with_the_observable():
    qubits = pt.Qubits(pt.Chain(14))
    x, z = qubits.pauli_x, qubits.pauli_z
    evolution = pt.time_evolution(2 * heisenberg(qubits) + 0.4 * sum(x) + 0.3 * sum(z), 3.0, time_step=0.1)
    expectation = pt.expectation(z[2], qubits.neel_state(), evolution)
    far = 0.01 * z[2] + 10 * (z[9] + z[10])
    from_windows = expectation.compute(method="linked_clusters", largest_window=7, target_error=0.1).derivative(far)
    right = expectation.compute(method="state_vector", target_error=0.1).derivative(far)
    assert abs(from_windows.value - right.value) > 0.05
    assert from_windows.estimated_error > abs(from_windows.value - right.value)


def test_the_time_step_is_not_measured_where_too_few_partners_fit():
    """In a window of 3 x 4 sites the observed qubit has one partner, and a single bond needs no time steps. In the lattice it is part of a chain."""
    lattice = pt.SquareLattice(3, 6)
    qubits = pt.Qubits(lattice)
    bonds = [((r, c), (r, c + 2)) for r in range(3) for c in range(4)] + [((0, c), (2, c)) for c in range(6)]
    hamiltonian = sum(exchange(qubits, lattice.site(*i), lattice.site(*j), 0.25) for i, j in bonds)
    state = qubits.computational_basis_state([int(site == lattice.site(1, 5)) for site in range(18)])
    expectation = pt.expectation(qubits.pauli_z[1, 1], state, pt.time_evolution(hamiltonian, 1.0, time_step=0.25))
    fine = pt.expectation(qubits.pauli_z[1, 1], state, pt.time_evolution(hamiltonian, 1.0, time_step=0.02)).compute(method="state_vector").value
    for options in (dict(method="linked_clusters", largest_window=16), dict(method="path_tube")):
        result = expectation.compute(target_error=0.01, **options)
        assert abs(expectation.compute(method="state_vector").value - fine) <= result.time_step_error + 1e-9
        assert result.time_step_error > 1e-5


def mirror_circuit(sites):
    """A kicked Ising chain at its self-dual point. After as many periods as there are sites, everything that was at one end is at the other."""
    qubits = pt.Qubits(pt.Chain(sites))
    x, z = qubits.pauli_x, qubits.pauli_z
    period = pt.time_evolution(np.pi / 4 * sum(x[i] * x[i + 1] for i in range(sites - 1)), 1, time_step=1).then(
        pt.time_evolution(np.pi / 4 * sum(z), 1, time_step=1))
    evolution = period
    for _ in range(sites - 1):
        evolution = evolution.then(period)
    return pt.expectation(z[0], qubits.all_zeros(), evolution)


def test_a_signal_from_the_other_end_of_the_chain():
    """No window holds the other end, and the change for the second initial state does not fall with the window size."""
    assert_not_fooled(mirror_circuit(43), 20, target_error=0.05, right=1.0, at_least=0.3)


def test_a_path_tube_that_has_lost_the_state():
    """How much is discarded depends on the machine: many configurations have equal weights, and rounding decides which of them are kept."""
    for configurations in (1024, 64):
        result = mirror_circuit(20).compute(method="path_tube", target_error=0.05, max_configurations=configurations)
        assert not result.converged and result.estimated_error > 10
        assert (result.estimated_error == np.inf) == (result.discarded_weight >= 5)


def pulse_echo(columns, field, duration, angle=np.pi / 2, more=0.0):
    """An Ising ladder. The pulse turns the Hamiltonian into its negative, except for an error of its angle, and only the kick at the far end
    disturbs the echo. Afterwards the evolution can go on."""
    lattice = pt.SquareLattice(2, columns)
    qubits = pt.Qubits(lattice)
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = -sum(z[i] * z[j] for i, j in lattice.bonds) - field * sum(x)
    evolution, longer = (pt.time_evolution(hamiltonian, time) for time in (duration, duration + more))
    pulse = pt.time_evolution(sum(z[i] if sum(lattice.position(i)) % 2 else y[i] for i in range(2 * columns)), angle)
    kick = pt.time_evolution(x[1, columns - 1], np.pi / 2)
    return pt.expectation(z[0, 0], qubits.all_zeros(), evolution.then(kick).then(pulse).then(longer))


def test_an_echo_made_with_pulses_and_a_generous_target():
    """At every time that is looked at on the way, the observable has relaxed in all windows, so they agree better than they should."""
    assert_not_fooled(pulse_echo(7, 2.5, 3.0), 12, target_error=0.1)
    assert_not_fooled(pulse_echo(8, 2.5, 4.0, 1.02 * np.pi / 2), 14, target_error=0.05)


def test_an_echo_that_is_followed_by_more():
    """In the end the qubits are entangled again, but the windows know as little of the kick as before."""
    expectation = pulse_echo(8, 3.0, 3.5, more=0.4)
    assert_not_fooled(expectation, 14, target_error=0.05)
    series = expectation.time_series(method="linked_clusters", largest_window=14, target_error=0.05)
    right = expectation.time_series(method="state_vector", target_error=0.05).values
    wrong = abs(series.values - right) > 0.05
    assert wrong[-1] and not (wrong & series.converged).any()


def test_an_echo_of_no_more_than_the_observable_sees():
    """A kicked Ising chain. On the way back, the qubits that the observable no longer sees do something else, and stay entangled."""
    sites, periods, coupling, field, tilt = 16, 15, 0.70, 0.73, 0.51
    qubits = pt.Qubits(pt.Chain(sites))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z

    def step(hamiltonian):
        return pt.time_evolution(hamiltonian, 1, time_step=1)

    bonds = step(coupling * sum(z[i] * z[i + 1] for i in range(sites - 1)))
    forward = bonds.then(step(field * sum(x) + tilt * sum(z)))
    evolution = forward
    for _ in range(periods - 1):
        evolution = evolution.then(forward)
    evolution = evolution.then(step(np.pi / 2 * x[13])).then(step(np.pi / 2 * sum(y[i] if i % 2 else z[i] for i in range(sites))))
    for periods_left in range(periods, 0, -1):
        seen, other = range(min(sites, periods_left + 1)), range(periods_left + 1, sites)
        back = sum(field * x[i] + (tilt if i % 2 else -tilt) * z[i] for i in seen) + sum(0.3 * x[i] + 0.5 * y[i] + 0.4 * z[i] for i in other)
        evolution = evolution.then(step(back)).then(bonds)
    assert_not_fooled(pt.expectation(z[0], qubits.all_zeros(), evolution), 13, target_error=0.05)


def test_the_entanglement_tells_an_echo_from_other_evolutions():
    for angle, more, smallest, largest in ((1.02 * np.pi / 2, 0, 0.0, 0.05), (np.pi / 2, 1.0, 0.0, 0.05), (2.0, 0, 0.5, 1.0)):
        expectation = pulse_echo(4, 2.5, 2.0, angle, more)
        times = np.linspace(0, expectation.evolution.duration, 13)
        left = WindowProblems(expectation, times, window_families(expectation, 6), 1e9).entanglement_left(6)
        assert left[:4].min() > 0.8 and smallest <= left[-1] <= largest


def test_the_derivative_with_respect_to_something_that_only_the_largest_windows_hold():
    """The windows grow until they hold it, unless the user does not allow this."""
    qubits = pt.Qubits(pt.Chain(30))
    x, y = qubits.pauli_x, qubits.pauli_y
    hop = [0.5 * (x[i] * x[i + 1] + y[i] * y[i + 1]) for i in range(29)]
    state = qubits.computational_basis_state([int(i == 3) for i in range(30)])
    problem = pt.expectation(qubits.pauli_z[0], state, pt.time_evolution(sum(hop), 3.0, time_step=0.2))
    result, small = (problem.compute(method="linked_clusters", target_error=1e-9, largest_window=size) for size in (None, 20))
    assert result.window_size < 30 and result.window_error < 1e-9
    assert abs(result.derivative(hop[21]).value) <= result.derivative(hop[21]).estimated_error < 1e-9
    with pytest.warns(UserWarning, match="too small for the derivative"):
        derivative = small.derivative(hop[21])
    assert derivative.estimated_error == np.inf


def test_a_coarse_time_step_matters_wherever_it_is_coarse():
    """The strong coupling is far from the observable. With this time step it acts as if it were not there."""
    qubits = pt.Qubits(pt.Chain(20))
    x, y = qubits.pauli_x, qubits.pauli_y
    hamiltonian = sum((31.4 if i == 15 else 0.5) * (x[i] * x[i + 1] + y[i] * y[i + 1]) for i in range(19))
    state = qubits.computational_basis_state([int(i == 15) for i in range(20)])
    evolution = pt.expectation(qubits.pauli_z[0], state, pt.time_evolution(hamiltonian, 9.0, time_step=0.1))
    right = evolution.with_evolution(evolution.evolution.with_time_steps(1 / 16)).compute(method="state_vector", target_error=0.05).value
    for method in ("linked_clusters", "path_tube"):
        result = evolution.compute(method=method, target_error=0.05)
        assert abs(result.value - right) > 0.05 and not result.converged
    assert not evolution.time_series(method="path_tube", target_error=0.05).converged.any()
    strong_nearby = pt.time_evolution(hamiltonian + 100 * qubits.pauli_z[0], 9.0, time_step=0.1)
    assert not evolution.with_evolution(strong_nearby).compute(method="path_tube", target_error=0.05).converged


def test_a_time_step_that_is_coarse_everywhere_is_measured_around_the_observable():
    qubits = pt.Qubits(pt.SquareLattice(4, 4))
    evolution = pt.time_evolution(4 * heisenberg(qubits), 0.4, time_step=0.2)
    assert evolution.splitting.coarseness > 2
    result = pt.expectation(qubits.pauli_z[5], qubits.neel_state(), evolution).compute(method="path_tube", target_error=0.5)
    assert np.isfinite(result.time_step_error)


def test_couplings_that_fall_off_slowly():
    """Every family of windows adds only a few of the couplings, so the value changes little although much is still missing. The exact value is a
    product over all other sites."""
    lattice, duration = pt.SquareLattice(5, 5), 0.3
    qubits, points, middle = pt.Qubits(lattice), np.array(lattice.coordinates), lattice.center
    couplings = 0.5 / (np.linalg.norm(points[:, None] - points[None], axis=2) + np.eye(25))
    hamiltonian = sum(float(couplings[i, j]) * qubits.pauli_z[i] * qubits.pauli_z[j] for i in range(25) for j in range(i + 1, 25))
    expectation = pt.expectation(qubits.pauli_x[middle], qubits.product_state([[2, 1]] * 25), pt.time_evolution(hamiltonian, duration))
    result = expectation.compute(method="linked_clusters", target_error=0.03, largest_window=11)
    angles = 2 * duration * np.delete(couplings[middle], middle)
    exact = 0.8 * np.prod(np.cos(angles) - 0.6j * np.sin(angles)).real
    assert 0.2 < abs(result.value - exact) < result.window_error
