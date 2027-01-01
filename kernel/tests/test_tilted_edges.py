"""The influence of the edge of the windows as an estimate of their error."""
import warnings

import numpy as np
import pytest

import pathtube as pt
from pathtube import linked_cluster
from pathtube.embedded_windows import EmbeddedWindows, can_be_embedded, density_of, have_one_axis
from pathtube.linked_cluster import both_problems, window_families
from pathtube.operators import Operator
from pathtube.solver import Solver
from pathtube.tilted_edges import PAULI, SAFETY, SIDES, Edges, couplings_dominate, edges_of, tilted, weakest_links


def magnet(shape, field, duration, state=None, time_step=0.1, observed=None):
    qubits = pt.Qubits(pt.SquareLattice(*shape))
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = -sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - field * sum(x)
    site = shape[1] * (shape[0] // 2) + shape[1] // 2 if observed is None else observed
    state = qubits.all_zeros() if state is None else qubits.computational_basis_state(state)
    return pt.expectation(z[site], state, pt.time_evolution(hamiltonian, duration, time_step=time_step))


def antiferromagnet(shape, duration):
    qubits = pt.Qubits(pt.SquareLattice(*shape))
    pauli = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = 0.25 * sum(p[i] * p[j] for i, j in qubits.lattice.bonds for p in pauli)
    return pt.expectation(qubits.pauli_z[shape[1] + 1], qubits.neel_state(), pt.time_evolution(hamiltonian, duration, time_step=0.1))


@pytest.mark.parametrize("vector", [(0, 0, 1), (0, 0, -1), (1, 0, 0), (0.3, -0.2, 0.4), (0, 0, 0), (1e-9, 0, 0),
                                    np.ones(3) / np.sqrt(3), -np.ones(3) / 2])
def test_the_polarization_is_turned_to_four_sides(vector):
    vector = np.array(vector, dtype=float)
    density = (np.eye(2) + np.einsum("a,aij->ij", vector, PAULI)) / 2
    found = [np.einsum("ij,aji->a", tilted(density, *side), PAULI).real for side in SIDES]
    sides = [(turned - np.cos(np.pi / 4) * vector) / np.sin(np.pi / 4) for turned in found]
    for side in sides:
        assert np.linalg.norm(side) == pytest.approx(1) and side @ vector == pytest.approx(0, abs=1e-8)
    assert sides[0] == pytest.approx(-sides[1]) and sides[2] == pytest.approx(-sides[3]) and sides[0] @ sides[2] == pytest.approx(0, abs=1e-9)
    assert all(np.linalg.eigvalsh(tilted(density, *side)).min() > -1e-12 for side in SIDES)


def test_many_densities_at_once():
    states = np.random.default_rng(1).normal(size=(5, 2, 2)) @ [1, 1j]
    densities = np.array([density_of(state / np.linalg.norm(state)) for state in states])
    assert np.allclose(tilted(densities, 1, -1), [tilted(density, 1, -1) for density in densities])


@pytest.mark.parametrize("expectation", [magnet((6, 6), 1.0, 1.0), antiferromagnet((6, 6), 1.0)])
def test_the_influence_is_that_of_the_problems_with_tilted_edges(expectation):
    """In the antiferromagnet, the tilted fields do not conserve the number of ones, although the evolution does."""
    families = window_families(expectation, 9)
    given, _ = both_problems(expectation, np.array([expectation.evolution.duration]), families, 1e9)
    given = given if isinstance(given, EmbeddedWindows) else EmbeddedWindows(given)
    edges, size = Edges(given), families.sizes[-1]
    for turned in edges.tilted:
        total = 0.0
        for region, weight, strings in turned.parts(size):
            number = turned.pose(region)[0]
            for string in strings:
                local = Operator({tuple((number[site], letter) for site, letter in string): 1.0})
                total += weight * turned.problem(number, local).compute(method="state_vector").value
        assert turned.value(size)[-1] == pytest.approx(total, abs=1e-10)
    changes = [abs(turned.value(size) - given.value(size)) for turned in edges.tilted]
    assert min(change[-1] for change in changes) > 1e-6
    assert edges.influence(size) == pytest.approx(SAFETY * np.max(changes, axis=0)) and edges.updates_needed(size) == 0


def test_only_ising_couplings_have_a_mean_field_and_edges():
    qubits = pt.Qubits(4)
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z

    def is_used(*terms):
        return have_one_axis(pt.time_evolution(sum(terms), 1.0, time_step=0.5).gates)

    tilted_axis = [(x[i] + 2 * z[i]) * (x[i + 1] + 2 * z[i + 1]) for i in range(3)]
    assert is_used(z[0] * z[1], z[1] * z[2], x[0], y[2]) and is_used(-2 * x[0] * x[1], 0.1 * x[2] * x[3], z[1]) and is_used(*tilted_axis)
    assert is_used(x[0] * z[1], z[1] * y[2], y[2] * z[3])                               # one axis for every qubit is enough
    assert not is_used(x[0] * x[1], z[1] * z[2])
    assert not is_used(x[0] * x[1] + y[0] * y[1]) and not is_used(x[0] * x[1] + 0.01 * z[0] * z[1])
    given, _ = both_problems(antiferromagnet((4, 4), 1.0), np.array([1.0]), window_families(antiferromagnet((4, 4), 1.0), 9), 1e9)
    assert not can_be_embedded(given) and not isinstance(given, EmbeddedWindows) and edges_of(given) is None
    given, second = both_problems(magnet((4, 4), 1.0, 1.0), np.array([1.0]), window_families(magnet((4, 4), 1.0, 1.0), 9), 1e9)
    assert edges_of(given) is edges_of(given) is not None and isinstance(second, EmbeddedWindows)


def test_a_window_that_holds_everything_has_no_edge():
    expectation = magnet((3, 3), 1.0, 1.0)
    families = window_families(expectation, 9)
    given, _ = both_problems(expectation, np.array([1.0]), families, 1e9)
    assert families.is_whole(families.sizes[-1]) and edges_of(given).influence(families.sizes[-1]) == 0


@pytest.mark.parametrize("field, duration", [(0.5, 5.0), (0.7, 3.0)])
def test_a_magnet_in_a_weak_field_can_be_followed_for_a_long_time(monkeypatch, field, duration):
    expectation = magnet((4, 5), field, duration, time_step=0.05)
    exact = expectation.compute(method="state_vector").value
    found = expectation.compute(method="linked_clusters", largest_window=12, target_error=0.02)
    assert found.converged and found.window_size <= 12 and abs(found.value - exact) < found.estimated_error
    monkeypatch.setattr(linked_cluster, "edges_of", lambda windows: None)
    without = expectation.compute(method="linked_clusters", largest_window=12, target_error=0.02)
    assert not without.converged and without.estimated_error > 2 * found.estimated_error


@pytest.mark.parametrize("field, duration", [(0.3, 3.0), (0.6, 4.0), (1.0, 2.5)])
@pytest.mark.parametrize("kind", ["one", "domain"])
def test_flipped_spins_outside_of_the_windows_are_noticed(kind, field, duration):
    """They lie just outside of the windows that are enough without them."""
    qubits = pt.Qubits(17)
    x, z = qubits.pauli_x, qubits.pauli_z
    evolution = pt.time_evolution(-sum(z[i] * z[i + 1] for i in range(16)) - field * sum(x), duration, time_step=0.05)
    for observable, target in ((z[0], 0.05), (z[0] * z[1], 0.02)):
        size = pt.expectation(observable, qubits.all_zeros(), evolution).compute(
            method="linked_clusters", largest_window=10, target_error=target).window_size
        state = [int(site == size if kind == "one" else site >= size) for site in range(17)]
        expectation = pt.expectation(observable, qubits.computational_basis_state(state), evolution)
        found = expectation.compute(method="linked_clusters", largest_window=10, target_error=target)
        assert abs(found.value - expectation.compute(method="state_vector").value) <= found.estimated_error


def test_windows_grow_for_a_derivative():
    """The value settles in small windows, because the edges hardly matter for it. A field at a distance needs larger ones."""
    qubits = pt.Qubits(pt.Chain(16))
    x, z = qubits.pauli_x, qubits.pauli_z
    problem = pt.expectation(x[8], qubits.all_zeros(),
                             pt.time_evolution(-sum(z[i] * z[i + 1] for i in range(15)) - 0.7 * sum(x), 1.0, time_step=0.05))
    result, exact = (problem.compute(method=method, target_error=2e-3) for method in ("linked_clusters", "state_vector"))
    assert result.window_size <= 6
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for site in (8, 10, 13, 15):
            found, expected = result.derivative(-x[site]), exact.derivative(-x[site])
            assert abs(found.value - expected.value) <= found.estimated_error < 5e-3


def test_derivatives_do_not_need_the_edges():
    """They say nothing about a perturbation outside of the windows, for which there is the second state."""
    expectation, x = magnet((4, 4), 0.6, 1.4), pt.Qubits(pt.SquareLattice(4, 4)).pauli_x
    result, exact = (expectation.compute(method=method, target_error=0.03) for method in ("linked_clusters", "state_vector"))
    assert np.ndim(result._series.from_the_edge) == 1
    for perturbation in (x[5], x[15], sum(x)):
        found = result.derivative(perturbation)
        assert abs(found.value - exact.derivative(perturbation).value) <= found.estimated_error


@pytest.mark.parametrize("method", ["linked_clusters", "windowed_path_tube"])
def test_an_evolution_that_takes_no_time(method):
    qubits = pt.Qubits(40)
    x, z = qubits.pauli_x, qubits.pauli_z
    evolution = pt.time_evolution(sum(z[i] * z[i + 1] for i in range(39)) + 0.5 * sum(x), 0.0)
    assert pt.expectation(z[20], qubits.all_zeros(), evolution).compute(method=method, largest_window=13).value == pytest.approx(1.0)


def test_every_time_of_a_series_has_the_influence_up_to_then():
    expectation = magnet((4, 5), 0.5, 4.0)
    series = expectation.time_series(method="linked_clusters", largest_window=12, target_error=0.02)
    exact = expectation.time_series(method="state_vector")
    assert np.all(np.abs(series.values - exact.values) <= series.estimated_errors) and np.all(np.diff(series.estimated_errors) > -1e-3)


def test_the_edges_are_turned_only_if_the_couplings_are_stronger_than_the_fields():
    qubits = pt.Qubits(5)
    x, z = qubits.pauli_x, qubits.pauli_z
    ring = sum(z[i] * z[(i + 1) % 5] for i in range(5))

    def dominate(evolution):
        return couplings_dominate(evolution.gates)

    def with_field(strength, along=x, duration=6.0):
        return pt.time_evolution(ring + strength * sum(along), duration, time_step=0.05)

    assert dominate(with_field(1.9)) and not dominate(with_field(2.3)) and not dominate(with_field(-2.3, z))
    assert dominate(with_field(5.0, duration=0.2)) and not dominate(with_field(5.0, duration=0.5))
    assert not dominate(with_field(1.5).then(with_field(4.0, duration=2.0)).then(with_field(0.1)))
    pulse, pause = pt.time_evolution(np.pi / 4 * sum(x), 1.0), pt.time_evolution(ring, 0.1)
    assert dominate(pulse.then(with_field(1.0))) and dominate(with_field(1.0).then(pulse))
    assert not dominate(pause.then(pulse).then(pause).then(pulse))
    assert dominate(pt.time_evolution(lambda t: ring + 1.5 * np.cos(t) * sum(x), 3.0, time_step=0.05))
    assert not dominate(pt.time_evolution(lambda t: ring + 5 * np.exp(-(t - 2) ** 2) * sum(x), 3.0, time_step=0.05))


def test_strong_couplings_do_not_make_up_for_weak_links():
    assert weakest_links({(0, 1): 3.0, (1, 2): 0.3, (2, 3): 3.0, (5, 6): 2.0}) == {(0, 1): 0.3, (1, 2): 0.3, (2, 3): 0.3, (5, 6): 2.0}
    assert weakest_links({(0, 1): 3.0, (1, 2): 2.0, (0, 2): 1.0}) == {(0, 1): 2.0, (1, 2): 2.0, (0, 2): 1.0}       # the third one is not needed
    qubits = pt.Qubits(8)
    x, z = qubits.pauli_x, qubits.pauli_z

    def chain_of_pairs(weak, field):
        bonds = sum((weak if i % 2 else 3.0) * z[i] * z[i + 1] for i in range(7))
        return couplings_dominate(pt.time_evolution(-bonds - field * sum(x), 8.0, time_step=0.05).gates)

    assert chain_of_pairs(3.0, 2.9) and not chain_of_pairs(0.3, 2.9) and not chain_of_pairs(0.3, 0.7)


def strong_field():
    """The spins point along the field. Those that are flipped far away are passed on by the couplings."""
    qubits = pt.Qubits(16)
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = -sum(x[i] * x[i + 1] for i in range(15)) - 10.0 * sum(z)
    state = qubits.computational_basis_state([int(i >= 8) for i in range(16)])
    return pt.expectation(z[0], state, pt.time_evolution(hamiltonian, 5.0, time_step=0.02))


def field_along_the_couplings():
    qubits = pt.Qubits(14)
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = -sum(z[i] * z[i + 1] for i in range(13)) - 1.3366 * sum(x) - 2.8561 * sum(z)
    state = qubits.computational_basis_state([int(i == 7) for i in range(14)])
    return pt.expectation(z[0], state, pt.time_evolution(hamiltonian, 25.0, time_step=0.03))


def pulses():
    qubits = pt.Qubits(15)
    x, z = qubits.pauli_x, qubits.pauli_z
    pause, pulse = pt.time_evolution(-sum(z[i] * z[i + 1] for i in range(14)), 0.1), pt.time_evolution(np.pi / 4 * sum(x), 1.0)
    evolution = pause.then(pulse)
    for _ in range(49):
        evolution = evolution.then(pause).then(pulse)
    return pt.expectation(x[0], qubits.product_state([[1, -1 if i >= 7 else 1] for i in range(15)]), evolution)


@pytest.mark.parametrize("problem", [strong_field, field_along_the_couplings, pulses])
def test_spins_that_are_passed_on_in_strong_fields(problem):
    """The couplings are of the Ising type, but in a strong field they act like an exchange."""
    expectation = problem()
    exact = expectation.compute(method="state_vector").value
    for target in (0.02, 0.05):
        found = expectation.compute(method="linked_clusters", target_error=target, largest_window=12)
        assert abs(found.value - exact) < (target if found.converged else found.estimated_error)


def test_the_units_of_energy_and_time_do_not_matter():
    qubits = pt.Qubits(pt.SquareLattice(4, 4))
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian, values = -sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - sum(x), []
    for unit in (1.0, 1e13):
        problem = pt.expectation(z[2, 2], qubits.all_zeros(), pt.time_evolution(hamiltonian * (1 / unit), 1.0 * unit, time_step=0.1 * unit))
        given, _ = both_problems(problem, np.array([unit]), window_families(problem, 9), 1e9)
        values.append((given.value(9)[-1], edges_of(given).influence(9)[-1]))
    assert values[0] == pytest.approx(values[1], rel=1e-6) and values[0][1] > 1e-4


def test_edges_that_were_too_much_work_are_tried_again(monkeypatch):
    """The solver goes on in stages with more and more work, and the last one must not end because all windows are known."""
    monkeypatch.setattr(linked_cluster, "SITES_FOR_THE_SECOND_STATE", 9)
    monkeypatch.setattr(linked_cluster, "PROMISING", np.inf)
    solver, errors = Solver(magnet((8, 8), 0.7, 4.0), "linked_clusters", 0.02, 1e9, 16, None, 4), []
    for most_updates in (1e9, np.inf):
        solver.solve_windows(most_updates)
        assert [len(history) for history in solver.windows.histories] == [len(solver.sizes)] * 2
        errors.append(solver.windows.window_errors[-1])
    assert errors[0] > 0.02 > 2 * errors[1]
