import time

import numpy as np
import pytest
from exact import exact_expectation

import pathtube as pt
from pathtube import linked_cluster, solver, window_problems
from pathtube.state_vector import BYTES_PER_TRANSITION, bytes_needed, definite_ones
from pathtube.windows import Graph, WindowFamilies, sites_of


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


def test_sizes_of_the_windows():
    """The sizes at which most windows grow, and not those at which only a few near the edges do."""
    def sizes(lattice, largest_window):
        qubits = pt.Qubits(lattice)
        evolution = pt.time_evolution(heisenberg(qubits), 0.1, time_step=0.1)
        middle = lattice.site(lattice.rows // 2, lattice.columns // 2)
        return linked_cluster.window_families(pt.expectation(qubits.pauli_z[middle], qubits.neel_state(), evolution), largest_window).sizes

    assert sizes(pt.SquareLattice(30, 30), 25) == [4, 5, 8, 9, 12, 16, 18, 21, 24]
    assert sizes(pt.Chain(12), 25) == [4, 5, 6, 7, 8, 9, 11, 12]


def test_rotated_and_mirrored_windows_are_computed_once():
    """Copies of a window share one simulation. The values have to be those of windows that are all computed one by one."""
    qubits = pt.Qubits(pt.SquareLattice(5, 5))
    x, y, z, bonds = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z, qubits.lattice.bonds
    lopsided = sum(x[i] * y[j] + 0.3 * z[i] for i, j in bonds)                       # the two qubits of a gate cannot be exchanged
    for hamiltonian, fewer in ((sum(z[i] * z[j] for i, j in bonds) + sum(x), 4), (lopsided, 1), (heisenberg(qubits), 1.5)):
        expectation = pt.expectation(sum(z) + x[7] * z[8], qubits.neel_state(), pt.time_evolution(hamiltonian, 0.4, time_step=0.2))
        once, all_of_them = (window_problems.WindowProblems(expectation, [0.4], linked_cluster.window_families(expectation, 9), 1e9)
                             for _ in range(2))
        all_of_them.pose = lambda region: ({site: index for index, site in enumerate(sites_of(region))}, region)
        assert once.value(9) == pytest.approx(all_of_them.value(9), abs=1e-11)
        assert fewer * len(once.solved) <= len(all_of_them.solved)


def test_equal_windows_are_computed_once(monkeypatch):
    """On a larger lattice there are more windows, but no more different ones."""
    solved, solve = [], window_problems.values_in_windows
    monkeypatch.setattr(window_problems, "values_in_windows", lambda windows, *rest: solved.extend(windows) or solve(windows, *rest))

    def number_of_problems(rows, columns):
        qubits = pt.Qubits(pt.SquareLattice(rows, columns))
        ising = sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds) + sum(qubits.pauli_x)
        expectation = pt.expectation(sum(qubits.pauli_z), qubits.all_zeros(), pt.time_evolution(ising, 0.2, time_step=0.1))
        solved.clear()
        problems = window_problems.WindowProblems(expectation, [0.2], linked_cluster.window_families(expectation, 9), 1e9)
        problems.value(9)
        assert len(solved) == len(problems.solved)
        return len(solved)

    assert number_of_problems(8, 9) == number_of_problems(11, 10) < 100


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
    of_the_windows = derivative.estimated_error - whole.estimated_error           # the whole problem has only the error of the time step
    assert whole.estimated_error < 0.01 and abs(derivative.value - whole.value) < of_the_windows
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
    assert method(pt.SquareLattice(3, 8), 0.5, largest_window=4, memory_limit="200MB") == "PathTubeResult"    # and the memory as well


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
        problem = result._expectation
        same, fine = (problem.with_evolution(problem.evolution.with_time_steps(factor)).compute(**options) for factor in (1, 0.25))
    assert result.converged and abs(same.value - fine.value) < result.time_step_error


@pytest.mark.parametrize("method", ["linked_clusters", "state_vector"])
def test_derivatives_do_not_depend_on_earlier_ones(method):
    """What one backward pass has found is used again for the next derivative."""
    qubits = pt.Qubits(pt.SquareLattice(3, 4))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    ising = sum(z[i] * z[j] for i, j in qubits.lattice.bonds)
    heisenberg = sum(p[i] * p[j] for p in (x, y, z) for i, j in qubits.lattice.bonds) / 4
    for hamiltonian, state, observable in ((ising + sum(x), qubits.all_zeros(), z[5] + 0.3 * x[2] * x[6]), (heisenberg, qubits.neel_state(), z[5]),
                                           (ising + 0.2 * z[0], qubits.product_state([[1, 1]] * 12), x[5])):
        expectation = pt.expectation(observable, state, pt.time_evolution(hamiltonian, 0.5, time_step=0.1))
        result = expectation.compute(method=method, target_error=0.1)
        changes = [x[5], z[5] * z[6], z[1], x[5] * x[6] + y[5] * y[6], x[0], z[5] * z[6], x[5] + 0.5 * z[5] * z[9]]
        changes = [change for change in changes if set(map(frozenset, (dict(string) for string in change.terms))) <= set(
            frozenset(dict(string)) for string in hamiltonian.terms)]
        assert len(changes) > 1
        together = [result.derivative(change) for change in changes]
        for change, found in zip(changes, together):
            alone = expectation.compute(method=method, target_error=0.1).derivative(change)
            assert found.value == pytest.approx(alone.value, abs=1e-12) and found.estimated_error == pytest.approx(alone.estimated_error, abs=1e-12)
            step = 1e-4
            values = [pt.expectation(observable, state, pt.time_evolution(hamiltonian + sign * step * change, 0.5, time_step=0.05, order=4))
                      .compute(method="state_vector").value for sign in (1, -1)]
            assert abs(found.value - (values[0] - values[1]) / (2 * step)) < found.estimated_error + 0.02


def test_translated_windows_with_other_bonds_have_weights_of_their_own():
    """The windows at two places can look alike although different sites are neighbours in them."""
    strengths = {(site, site + 1): 1.0 for site in range(19)} | {(6, 11): 0.01, (8, 13): 0.01, (9, 14): 0.01}
    families = WindowFamilies(Graph(strengths), [1 << site for site in range(20)], 12)
    for size in families.sizes:
        for support in families.supports:
            assert families.weights_and_overlaps(support, size) == list(families.compute_weights(support, families.holding(support, size)))


@pytest.mark.parametrize("power, every_site", [(6, True), (3, False), (0, False)])
def test_couplings_at_all_distances(power, every_site):
    """There are thousands of loops, but only those of strong couplings are centers. All equal couplings give no windows at all."""
    qubits = pt.Qubits(40)
    z, x = qubits.pauli_z, qubits.pauli_x
    hamiltonian = sum(1 / (j - i) ** power * z[i] * z[j] for i in range(40) for j in range(i + 1, 40)) + sum(x)
    observable = sum(z) / 40 if every_site else z[20]
    expectation = pt.expectation(observable, qubits.all_zeros(), pt.time_evolution(hamiltonian, 0.2, time_step=0.05))
    started = time.perf_counter()
    families = linked_cluster.window_families(expectation, 25)
    regions = sum(len(families.weights(support, size)) for support in families.supports for size in families.sizes)
    assert time.perf_counter() - started < 20 and regions < 100_000
    assert bool(families.sizes) == (power > 0)


def test_the_memory_limit_holds_for_what_derivatives_have_in_common():
    """If the transitions of a driven evolution do not fit into the memory, they are computed again, with the same result."""
    qubits = pt.Qubits(14)
    x, z, strengths = qubits.pauli_x, qubits.pauli_z, np.random.default_rng(1).uniform(0.5, 1.5, size=14)
    ising = sum(float(strengths[i]) * z[i] * z[i + 1] for i in range(13))
    evolution = pt.time_evolution(lambda t: (1 + t) * ising + (1.2 + 0.1 * t) * sum(x), 0.5, time_step=0.05)
    expectation = pt.expectation(sum(z) / 14, qubits.all_zeros(), evolution)
    values, kept = [], []
    for memory_limit in (1e9, 5e6):
        problems = window_problems.WindowProblems(expectation, [0.5], linked_cluster.window_families(expectation, 8), memory_limit)
        values.append([float(problems.derivative(8, term, memory_limit)[0]) for term in (x[7], z[3] * z[4], sum(x))])
        kept.append(sum(len(steps) for found in problems.transitions.values() for steps in found))
        assert kept[-1] * BYTES_PER_TRANSITION <= window_problems.SHARE_FOR_TRANSITIONS * memory_limit
    assert kept[1] < kept[0] and values[0] == pytest.approx(values[1], abs=1e-12)


def test_the_memory_limit_holds_for_the_time_step(monkeypatch):
    """The second state does not conserve the number of ones, so it needs far more memory than the given one."""
    needed, solve = [], window_problems.values_in_windows

    def recorded(windows, *rest):
        needed.extend(bytes_needed(len(states), definite_ones(states) if table.conserves_ones() else -1) for states, table, _ in windows)
        return solve(windows, *rest)

    monkeypatch.setattr(window_problems, "values_in_windows", recorded)
    qubits = pt.Qubits(pt.Chain(40))
    evolution = pt.time_evolution(heisenberg(qubits), 0.5, time_step=0.5)                      # coarse, so large windows are asked for
    expectation = pt.expectation(qubits.pauli_z[20], qubits.neel_state(), evolution)
    result = expectation.compute(method="linked_clusters", target_error=1e-7, memory_limit="1MB", largest_window=18)
    assert max(needed) <= 1e6 and np.isfinite(result.value)


def test_windows_for_a_constant():
    qubits = pt.Qubits(pt.Chain(30))
    evolution = pt.time_evolution(heisenberg(qubits), 0.5, time_step=0.1)
    assert pt.expectation(0.5 + 0 * qubits.pauli_z[0], qubits.neel_state(), evolution).compute(method="linked_clusters").value == 0.5


def test_a_derivative_that_the_smaller_windows_know_nothing_about():
    """Its error is infinite, not `nan`."""
    qubits = pt.Qubits(pt.Chain(30))
    expectation = pt.expectation(qubits.pauli_z[15], qubits.neel_state(), pt.time_evolution(heisenberg(qubits), 0.2, time_step=0.05))
    families = linked_cluster.window_families(expectation, 12)
    comparison = linked_cluster.Comparison(expectation, families, [6, 7, 8])
    assert not comparison.left_out.parts([6, 7, 8])[0].any()
    assert comparison.change([np.array([np.nan]), np.array([np.nan]), np.array([1e-6])])[0] == np.inf


def test_windows_that_settle_may_grow_further(monkeypatch):
    """Beyond the usual size, only if they are cheap or the last change was below the target."""
    monkeypatch.setattr(linked_cluster, "edges_of", lambda windows: None)         # with them, smaller windows are enough
    monkeypatch.setattr(solver, "LARGEST_WINDOW", 9)
    monkeypatch.setattr(solver, "LARGEST_SETTLING_WINDOW", 13)
    qubits = pt.Qubits(pt.SquareLattice(6, 6))

    def largest(duration, **options):
        expectation = pt.expectation(sum(qubits.pauli_z), qubits.all_zeros(), pt.time_evolution(sum(qubits.pauli_x) + sum(
            qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds), duration, time_step=0.05))
        return expectation.compute(method="linked_clusters", **options).window_size

    assert largest(0.3, target_error=1e-6) > 9                          # far from settled, but cheap
    monkeypatch.setattr(linked_cluster, "UPDATES_UNLESS_SETTLING", 0)
    assert largest(0.3, target_error=1e-12) == 9                        # neither
    assert any(largest(0.3, target_error=target) > 9 for target in (0.03, 0.01, 0.003, 0.001))
    assert largest(0.3, target_error=1e-6, largest_window=13) > 9       # what the user asks for is not questioned


def test_the_second_state_improves_the_error_if_the_target_is_out_of_reach(monkeypatch):
    """This changes neither the value nor whether the target is reached, and the error never falls below the change of the value itself."""
    qubits = pt.Qubits(pt.SquareLattice(6, 6))
    expectation = pt.expectation(qubits.pauli_z[2, 2], qubits.neel_state(), pt.time_evolution(heisenberg(qubits), 1.5, time_step=0.1))
    monkeypatch.setattr(linked_cluster, "SITES_FOR_THE_SECOND_STATE", 9)
    results = []
    for share in (0, 100):
        monkeypatch.setattr(linked_cluster, "SHARE_FOR_A_BETTER_ERROR", share)
        monkeypatch.setattr(linked_cluster, "UPDATES_FOR_A_BETTER_ERROR", 0)
        results.append(expectation.compute(method="linked_clusters", largest_window=15, target_error=1e-4))
    without, better = results
    assert without.value == better.value and not without.converged and not better.converged
    assert better.window_error != without.window_error
    assert better.window_error >= abs(better.convergence[-1][1] - better.convergence[-2][1])


def test_the_gates_of_many_windows_fit_into_the_memory(monkeypatch):
    """They are solved in several calls if one would take too much, with the same result."""
    qubits, calls, solve = pt.Qubits(pt.SquareLattice(6, 6)), [], window_problems.values_in_windows
    monkeypatch.setattr(window_problems, "values_in_windows", lambda windows, *rest: calls.append(len(windows)) or solve(windows, *rest))
    expectation = pt.expectation(qubits.pauli_z[2, 2], qubits.neel_state(), pt.time_evolution(heisenberg(qubits), 1.0, time_step=0.05))
    results, sizes = [], []
    for share in (0.25, 0):
        monkeypatch.setattr(window_problems, "SHARE_FOR_GATES", share)
        results.append(expectation.compute(method="linked_clusters", largest_window=9, target_error=0.1).value)
        sizes.append(max(calls))
        calls.clear()
    assert results[0] == results[1] and sizes[0] > sizes[1] == 1


def test_larger_windows_are_an_addition():
    """The usual sizes stay the same if larger windows are allowed, on lattices, on random graphs and with couplings at all distances."""
    lattices = pt.SquareLattice(8, 8), pt.KagomeLattice(5, 5), pt.TriangularLattice(7, 7), pt.Chain(40)
    graphs = [Graph(dict.fromkeys(lattice.bonds, 1.0)) for lattice in lattices]
    graphs.append(Graph({(i, j): (j - i) ** -3.0 for i in range(30) for j in range(i + 1, 30)}))
    for graph in graphs:
        site = len(graph.neighbours) // 2
        for support in (1 << site, 1 << site | 1 << min(graph.strengths[site])):
            usual, more = WindowFamilies(graph, [support], 16).sizes, WindowFamilies(graph, [support], 20, 16).sizes
            assert more[:len(usual)] == usual and (len(more) > len(usual) or usual[-1] == 16) and all(size > 16 for size in more[len(usual):])


def test_windows_beyond_the_usual_size_have_to_be_cheap(monkeypatch):
    """They are left out if they take too many updates, but not if somebody asks for them."""
    monkeypatch.setattr(linked_cluster, "edges_of", lambda windows: None)
    monkeypatch.setattr(solver, "LARGEST_WINDOW", 12)
    monkeypatch.setattr(solver, "LARGEST_SETTLING_WINDOW", 15)
    qubits = pt.Qubits(pt.Chain(40))
    x, z = qubits.pauli_x, qubits.pauli_z
    evolution = pt.time_evolution(sum(z[i] * z[i + 1] for i in range(39)) + sum(x), 3.0, time_step=0.05)
    expectation = pt.expectation(z[19] * z[20], qubits.all_zeros(), evolution)
    size = {}
    for updates in (np.inf, 1e6):
        monkeypatch.setattr(linked_cluster, "UPDATES_BEYOND_THE_USUAL_SIZE", updates)
        size[updates] = expectation.compute(method="linked_clusters", target_error=0.01).window_size
    asked_for = expectation.compute(method="linked_clusters", target_error=0.01, largest_window=15).window_size
    assert size[np.inf] == asked_for == 15 and size[1e6] <= 12


def test_a_derivative_leaves_out_windows_that_do_not_fit_twice(monkeypatch):
    """A derivative takes two states, so the largest windows of the value may be too large for it. The smaller ones still give one."""
    monkeypatch.setattr(linked_cluster, "edges_of", lambda windows: None)
    monkeypatch.setattr(solver, "LARGEST_WINDOW", 12)
    monkeypatch.setattr(solver, "LARGEST_SETTLING_WINDOW", 15)
    qubits = pt.Qubits(pt.Chain(40))
    x, z = qubits.pauli_x, qubits.pauli_z
    evolution = pt.time_evolution(sum(z[i] * z[i + 1] for i in range(39)) + sum(x), 3.0, time_step=0.05)
    expectation, limit = pt.expectation(z[19] * z[20], qubits.all_zeros(), evolution), int(1.5 * bytes_needed(15, -1))
    result = expectation.compute(method="linked_clusters", target_error=0.01, memory_limit=limit)
    assert result.converged and result.window_size == 15 and bytes_needed(result.window_size, -1, states=2) > limit
    derivative = result.derivative(sum(x))
    smaller = expectation.compute(method="linked_clusters", largest_window=14, target_error=1e-9).derivative(sum(x))
    assert derivative.value == pytest.approx(smaller.value, abs=1e-10) and np.isfinite(derivative.estimated_error)


@pytest.mark.parametrize("lattice", [pt.Chain(40), pt.SquareLattice(13, 13)])     # with the same surroundings for many windows
@pytest.mark.parametrize("model", ["ising", "heisenberg"])
def test_copies_of_a_window_are_joined_in_a_uniform_derivative(monkeypatch, lattice, model):
    """The derivative with respect to a uniform term is the sum of those with respect to its parts, and takes fewer states."""
    qubits, states, state_vector = pt.Qubits(lattice), [], window_problems.StateVector
    monkeypatch.setattr(window_problems, "StateVector", lambda *args, **options: states.append(args) or state_vector(*args, **options))
    x, z = qubits.pauli_x, qubits.pauli_z
    if model == "ising":
        hamiltonian, state = sum(z[i] * z[j] for i, j in lattice.bonds) + 1.5 * sum(x), qubits.all_zeros()
    else:
        hamiltonian, state = heisenberg(qubits) + 0.5 * sum(z), qubits.neel_state()
    expectation = pt.expectation(z[len(qubits) // 2], state, pt.time_evolution(hamiltonian, 0.5, time_step=0.1))
    on_bonds = [[z[i] * z[j] for i, j in lattice.bonds]] if isinstance(lattice, pt.Chain) else []
    for parts in ([(x if model == "ising" else z)[i] for i in range(len(qubits))], *on_bonds):
        found = []
        for total in (lambda result: result.derivative(sum(parts)).value, lambda result: sum(result.derivative(part).value for part in parts)):
            result = expectation.compute(method="linked_clusters", largest_window=8, target_error=1e-9)
            states.clear()
            found.append((total(result), len(states)))
        assert found[0][0] == pytest.approx(found[1][0], abs=1e-11) and found[0][1] < found[1][1], found
