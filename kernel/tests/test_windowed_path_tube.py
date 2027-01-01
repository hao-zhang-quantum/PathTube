"""A path tube in a large window next to exact small ones, on problems that are small enough for an exact value."""
import tracemalloc

import numpy as np
import pytest

import pathtube as pt
from pathtube import path_tube, windowed_path_tube
from pathtube.solver import Solver
from pathtube.windowed_path_tube import LargeWindowSolver, WindowWithTubes, corrected_values
from pathtube.windows import number_of_sites


def model(name, shape, duration):
    qubits = pt.Qubits(pt.SquareLattice(*shape))
    x, z, middle = qubits.pauli_x, qubits.pauli_z, (shape[0] // 2, shape[1] // 2)
    bonds = sum(z[i] * z[j] for i, j in qubits.lattice.bonds)
    hamiltonian, observable, state = {
        "ordered": (-bonds - sum(x), z[middle], qubits.all_zeros()),
        "critical": (-bonds - 3.04438 * sum(x), x[middle], qubits.product_state([[1, 1]] * len(qubits))),
        "tilted": (-bonds - 1.5 * sum(x) + 0.4 * sum(z), z[middle], qubits.all_zeros())}[name]
    return pt.expectation(observable, state, pt.time_evolution(hamiltonian, duration, time_step=0.1))


@pytest.fixture
def small_windows(monkeypatch):
    """So that a problem with 20 to 25 qubits needs a path tube."""
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 16)


@pytest.mark.parametrize("name, duration", [("ordered", 1.0), ("ordered", 1.5), ("critical", 0.6), ("critical", 0.9),
                                            ("tilted", 0.8), ("tilted", 1.1)])
@pytest.mark.slow
def test_the_error_is_not_larger_than_estimated(small_windows, name, duration):
    problem = model(name, (4, 6), duration)
    exact = problem.compute(method="state_vector").value
    for configurations in (1024, 4096):
        found = problem.compute(method="windowed_path_tube", largest_window=16, max_configurations=configurations)
        assert found.window_size > 16 and found.discarded_weight > 0
        assert abs(found.value - exact) < found.estimated_error
        assert found.estimated_error == pytest.approx(found.truncation_error + found.window_error + found.time_step_error)


def test_the_correction_is_exact_in_the_reference_window():
    problem = model("ordered", (3, 5), 1.2)
    window = WindowWithTubes(problem, 4, "path_tube", 1e9)
    window.exact_value = problem.compute(method="state_vector").value
    for configurations in (64, 256, 1024):
        assert window.reading(configurations).discarded_weight > 0
        assert corrected_values(window, configurations, window) == pytest.approx(np.full(4, window.exact_value), abs=1e-12)


@pytest.mark.parametrize("steps_per_part", [1, 2, 7, 1000])
def test_a_tube_that_keeps_few_states_has_the_same_value(steps_per_part):
    problem = model("tilted", (3, 5), 0.8)
    plan = problem.simulation_plan(4)
    for configurations in (64, 1024):
        for selection in ("path_tube", "amplitude"):
            usual = path_tube.run_once(problem, plan, configurations, selection)
            in_parts = path_tube.run_once(problem, plan, configurations, selection, steps_per_part)
            assert (in_parts.value, in_parts.corrected_value, in_parts.discarded_weight) == (
                usual.value, usual.corrected_value, usual.discarded_weight)
            assert in_parts.largest_shift == usual.largest_shift and len(in_parts.forward.states) == len(in_parts.backward) == 1


def test_the_memory_of_a_tube_that_keeps_few_states():
    problem = model("ordered", (5, 5), 1.0)
    plan, configurations = problem.simulation_plan(4), 16384
    needed, usual = (plan.bytes_of_matrices() + configurations * plan.bytes_per_configuration(only_value) for only_value in (True, False))
    assert needed < 0.7 * usual and plan.fits(configurations, usual) and not plan.fits(configurations, needed)
    assert plan.largest_number_of_configurations(None, usual, True) > 2 * plan.largest_number_of_configurations(None, usual) >= 2 * configurations
    tracemalloc.start()
    path_tube.run_once(problem, plan, configurations, "path_tube", plan.steps_per_part)
    largest = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert largest < needed


def test_errors_between_two_tubes():
    problem = model("critical", (3, 5), 0.8)
    window = WindowWithTubes(problem, 4, "path_tube", 1e9)
    window.exact_value = problem.compute(method="state_vector").value
    few, many = window.reading(256), window.reading(1024)
    between = window.errors_at(np.sqrt(few.discarded_weight * many.discarded_weight))
    assert between == pytest.approx((few.values + many.values) / 2 - window.exact_value, abs=1e-12)
    assert np.abs(window.errors_at(0.0)).max() < 1e-12 and np.isnan(window.errors_at(50.0)).all()
    tiny = 1e-3 * min(r.discarded_weight for r in window.readings.values() if r.discarded_weight)
    assert np.abs(window.errors_at(tiny)).max() < 1e-2 * np.abs(between).max()


def test_the_large_window_counts_once():
    """And everything else lies in windows that are solved exactly."""
    solver = Solver(model("ordered", (8, 8), 0.8), "linked_clusters", 0.05, 1e9, 12, None, 4)
    solver.result()
    families, support = solver.families, solver.families.supports[0]
    large = list(families.graph.growing_windows(support, 41))[-1]
    weights = families.weights(support, families.join(12, {support: large}))
    assert weights[large] == 1 and sum(weights.values()) == 1
    assert max(number_of_sites(region) for region in weights if region != large) <= 12


def test_a_large_window_that_holds_everything_is_the_original_problem():
    """No coupling is cut, so there is no field, and the path tube gets the gates, the states and the observable of the whole problem."""
    problem = model("ordered", (4, 5), 0.8)
    solver = Solver(problem, "linked_clusters", 0.05, 1e9, 12, None, 4)
    solver.result()
    large, (string,) = LargeWindowSolver(solver.windows, 1e9, 4, "path_tube"), problem.observable.terms
    large.problems_for_tubes = large.problems
    everything, part = (1 << 20) - 1, large.around(solver.families.supports[0], 14)
    number, original = solver.windows.problems[0].pose(everything)[0], solver.windows.problems[0].expectation
    posed = large.tubes(everything, string).problem
    assert solver.families.graph.within(solver.families.supports[0]) == everything
    assert len(posed.evolution.gates) == len(original.evolution.gates)
    for gate, other in zip(posed.evolution.gates, original.evolution.gates):
        assert gate.qubits == tuple(number[qubit] for qubit in other.qubits) and np.array_equal(gate.matrix, other.matrix)
    assert posed.compute(method="state_vector").value == pytest.approx(original.compute(method="state_vector").value, abs=1e-12)
    # A smaller window does get the field of its surroundings.
    inside = solver.windows.problems[0].pose(part)[0]
    assert len(large.tubes(part, string).problem.evolution.gates) > len(solver.windows.problems[0].gates_of(inside))


def test_several_terms_and_a_constant(small_windows):
    qubits = pt.Qubits(pt.SquareLattice(4, 6))
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = -sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - sum(x)
    observable = 0.5 + 0.7 * z[2, 2] * z[2, 3] - 0.4 * x[1, 2]
    problem = pt.expectation(observable, qubits.all_zeros(), pt.time_evolution(hamiltonian, 1.0, time_step=0.1))
    found = problem.compute(method="windowed_path_tube", largest_window=16, max_configurations=4096)
    assert abs(found.value - problem.compute(method="state_vector").value) < found.estimated_error < 0.2


def test_a_problem_in_which_everything_fits_into_a_small_window():
    problem = model("ordered", (2, 3), 1.0)
    found = problem.compute(method="windowed_path_tube", target_error=0.05)
    assert found.converged and found.window_error == 0 and found.value == pytest.approx(problem.compute(method="state_vector").value, abs=1e-9)


def test_many_different_terms_are_left_to_the_other_methods():
    """Terms that look the same from everywhere share their large window."""
    qubits = pt.Qubits(pt.SquareLattice(6, 6))
    x, z = qubits.pauli_x, qubits.pauli_z
    bonds, state = sum(z[i] * z[j] for i, j in qubits.lattice.bonds), qubits.all_zeros()
    uniform, disordered = (pt.time_evolution(-bonds - sum((1 + strength * site) * x[site] for site in range(36)), 0.8, time_step=0.1)
                           for strength in (0, 0.01))
    problems = [pt.expectation(observable, state, evolution)
                for observable, evolution in ((sum(z), uniform), (z[14], disordered), (sum(z), disordered))]
    solvers = [Solver(problem, "linked_clusters", 0.05, 1e9, 12, None, 4) for problem in problems]
    for solver in solvers:
        solver.result()
    assert [LargeWindowSolver(solver.windows, 1e9, 4, "path_tube").is_suitable() for solver in solvers] == [True, True, False]


def large_windows(problem, largest_exact=13):
    solver = Solver(problem, "linked_clusters", 0.02, 1e9, largest_exact, None, 4)
    solver.result()
    return LargeWindowSolver(solver.windows, 1e9, 4, "path_tube")


@pytest.mark.parametrize("name, duration", [("ordered", 1.2), ("ordered", 2.0), ("tilted", 1.0)])
@pytest.mark.slow
def test_path_tubes_show_how_much_the_edge_matters(monkeypatch, name, duration):
    """In a large window of 21 sites, the influence of the edge is known from exact calculations."""
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 13)
    problem = model(name, (8, 8), duration)
    large, (string,) = large_windows(problem), problem.observable.terms
    large.choose_time_steps(0.02)
    support, solved = large.families.supports[0], large.problems_for_tubes.solved
    region = large.around(support, 21)
    values = [large.exact_value(problems, region, string) for problems in (large.problems_for_tubes, *large.edges.tilted)]
    exact = windowed_path_tube.SAFETY_FOR_EDGES * max(abs(value - values[0]) for value in values[1:])
    before = {key: dict(found) for key, found in solved.items()}
    found = large.influence_of_the_edge(21, 8192)
    assert number_of_sites(region) == 21 and 0.9 * exact < found < 2 * exact + 0.01
    # The values of path tubes are not kept as if they were exact.
    key = large.problems_for_tubes.pose(region)[1]
    assert not solved.get(key) and all(solved[key].keys() == found.keys() for key, found in before.items())


@pytest.mark.slow
def test_the_edge_of_the_large_window_decides(monkeypatch):
    """Without it, the error comes from the exact windows and from the second initial state, and stays above the target."""
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 13)
    problem, errors = model("ordered", (5, 5), 2.0), {}
    exact = problem.compute(method="state_vector").value
    for shares in ((), (16, 4)):
        monkeypatch.setattr(windowed_path_tube, "SHARES_FOR_EDGES", shares)
        found = large_windows(problem).compute(0.1, 16384, 21)
        errors[shares] = found.window_error
        assert abs(found.value - exact) < found.truncation_error + found.window_error
    assert errors[()] > 0.5 and errors[16, 4] + found.truncation_error <= 0.1


@pytest.mark.parametrize("share, times", [(0.7, 2), (0.95, 1), (0.1, 1)])
def test_more_configurations_if_the_window_is_large_enough(monkeypatch, share, times):
    """Half of the target is meant for the path tubes. If the windows need more than the other half, the tubes get what is left, but not if that
    takes many more configurations."""
    large, asked_for, target = large_windows(model("ordered", (4, 5), 1.2)), [], 0.05
    monkeypatch.setattr(large, "window_error", lambda error_with, *others: (error_with(0.0) and share * target, 0.0))
    monkeypatch.setattr(large, "settle_time_steps", lambda *arguments: 0.0)

    def with_enough_configurations(parts, enough, *others, **options):
        asked_for.append(enough)
        return {place: 0.5 for place in large.places}, 0.45 * target if len(asked_for) == 1 else 0.2 * target, 1024 * len(asked_for)

    monkeypatch.setattr(large, "with_enough_configurations", with_enough_configurations)
    monkeypatch.setattr(large, "sizes", lambda most_sites: [18])
    found = large.compute(target)
    assert asked_for == pytest.approx([target / 2, (1 - share) * target][:times])
    assert found.configurations == 1024 * times and found.truncation_error == pytest.approx((0.45, 0.2)[times - 1] * target)


@pytest.mark.slow
def test_fewer_configurations_if_other_methods_are_left(small_windows, monkeypatch):
    monkeypatch.setattr(windowed_path_tube, "MOST_CONFIGURATIONS", 4096)
    monkeypatch.setattr(windowed_path_tube, "MOST_WITHOUT_BEING_ASKED", 1024)
    large = large_windows(model("ordered", (4, 5), 1.5))
    assert large.compute(1e-3, only_if_promising=True).configurations <= 1024 < large.compute(1e-3).configurations
    assert large.compute(None, 2048, only_if_promising=True).configurations == 2048            # the user has asked for them


@pytest.mark.parametrize("most_work, only_if_promising, all_of_them", [(1, True, False), (1, False, True), (1e12, True, True)])
def test_no_larger_window_after_much_work(monkeypatch, most_work, only_if_promising, all_of_them):
    """Unless it has been asked for."""
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 9)
    monkeypatch.setattr(windowed_path_tube, "WORK_WITHOUT_BEING_ASKED", most_work)
    large, asked_for, target = large_windows(model("ordered", (6, 6), 0.3), 9), [], 0.05
    monkeypatch.setattr(large, "settle_time_steps", lambda *arguments: 0.0)
    monkeypatch.setattr(large, "window_error", lambda error_with, *others: (error_with(0.0) and 2 * target, 0.0))

    def with_enough_configurations(parts, *others):
        asked_for.append(parts)
        for string, windows in parts:
            windows.large.reading(16)
        return {place: 0.5 for place in large.places}, 0.0, 16

    monkeypatch.setattr(large, "with_enough_configurations", with_enough_configurations)
    assert large.work() == 0 and large.compute(target, only_if_promising=only_if_promising) is not None
    assert len(asked_for) == (len(large.sizes(36)) if all_of_them else 1) and len(large.sizes(36)) > 1
    steps = {id(tubes): tubes.plan.entangling_steps * len(tubes.readings) for tubes in large.known.values()}
    assert large.work() >= 16 * sum(steps.values()) > 0


def test_the_second_state_is_followed_only_if_the_path_tubes_are_good_enough(monkeypatch):
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 9)
    large, followed = large_windows(model("ordered", (4, 5), 0.3), 9), []
    monkeypatch.setattr(large, "exact_values", lambda: followed.append(True) or windowed_path_tube.LargeWindowSolver.exact_values(large))
    monkeypatch.setattr(windowed_path_tube, "MOST_DISCARDED", -1.0)
    assert large.compute(0.05, only_if_promising=True) is None and not followed
    assert large.compute(0.05) is not None and followed == [True]


def test_exact_windows_come_first_if_they_take_less_time(small_windows, monkeypatch):
    large = large_windows(model("ordered", (4, 5), 1.2))
    short, long = (large_windows(model("ordered", (5, 5), duration)).updates_that_take_as_long(0.02) for duration in (0.5, 2.0))
    assert 1e9 < short < long < np.inf
    monkeypatch.setattr(large, "sizes", lambda most_sites: [])
    assert large.updates_that_take_as_long(0.02) == np.inf
    # They are allowed to take as long as the large window would, and only then it is tried.
    solver, calls = Solver(model("ordered", (6, 6), 1.2), "auto", 0.02, 1e9, None, None, 4), []
    for name in ("complete_state", "in_a_path_tube", "on_worldlines"):
        monkeypatch.setattr(solver, name, lambda *arguments, **options: (None, False))
    monkeypatch.setattr(solver, "windows_settle", lambda: False)
    monkeypatch.setattr(solver, "updates_instead_of_a_large_window", lambda: 7e10)
    monkeypatch.setattr(solver, "on_windows", lambda most_updates=np.inf: (calls.append(most_updates), (None, False))[1])
    monkeypatch.setattr(solver, "in_a_large_window", lambda: (calls.append("large"), (None, False))[1])
    solver.result()
    assert calls[-3:] == [7e10, "large", np.inf] and max(calls[:-3]) < 7e10


@pytest.mark.parametrize("window_error, more_windows", [(0.03, False), (0.01, True)])
def test_exact_windows_are_not_tried_if_a_larger_one_was_too_small(monkeypatch, window_error, more_windows):
    """The large window reaches further than exact ones, so these help only if its path tube was the problem."""
    monkeypatch.setattr(windowed_path_tube.LargeWindowSolver, "is_suitable", lambda self: True)
    monkeypatch.setattr(windowed_path_tube.LargeWindowSolver, "compute", lambda self, *arguments, **options: windowed_path_tube.LargeWindows(
        0.0, 0.03, window_error, 37, 1024, 0.01, [9, 37], [0.0, 0.0]))
    solver = Solver(model("critical", (6, 6), 0.9), "auto", 0.02, 1e9, None, None, 4)
    solver.on_windows(1e9)
    result, is_final = solver.in_a_large_window()
    assert result.window_error == window_error and not is_final and solver.larger_windows_help == more_windows


@pytest.mark.slow
def test_the_tubes_take_longer_time_steps(monkeypatch):
    """What this changes is subtracted as a part of their error, even if they discard nothing."""
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 12)
    problem = model("ordered", (4, 4), 1.0)
    fine = problem.with_evolution(problem.evolution.with_time_steps(1 / 16))
    exact, (string,) = fine.compute(method="state_vector").value, problem.observable.terms
    large = large_windows(fine, 12)
    large.choose_time_steps(0.02)
    support, coarse = large.families.supports[0], large.problems_for_tubes.expectation
    assert len(coarse.evolution) <= len(problem.evolution)
    off = abs(coarse.compute(method="state_vector").value - exact)
    windows = large.windows_of(support, string, 16)
    assert number_of_sites(large.around(support, 16)) == 16 and off > 1e-3
    value, error = windows.value_and_error(2 ** 16)
    assert windows.large.reading(2 ** 16).discarded_weight == 0
    assert abs(value - exact) < error < 0.02 and abs(value - exact) < 0.3 * off
    # With few configurations as well, both errors go.
    found = large.compute(0.02, 2048)
    assert abs(found.value - exact) < found.truncation_error + found.window_error
    # A target that is lower asks for shorter time steps.
    large.choose_time_steps(1e-5)
    assert len(large.problems_for_tubes.expectation.evolution) > len(coarse.evolution)


def chain_at_rest(flipped, duration, anisotropy=1.0, drive=None, **options):
    """A ferromagnetic chain of 16 spins, observed at one end. Nothing happens there before the flipped spins arrive from the other side."""
    qubits = pt.Qubits(pt.Chain(16))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = -0.5 * sum(x[i] * x[i + 1] + y[i] * y[i + 1] + anisotropy * z[i] * z[i + 1] for i in range(15))
    state = qubits.computational_basis_state([int(i in flipped) for i in range(16)])
    return pt.expectation(z[0], state, pt.time_evolution(drive(hamiltonian, x) if drive else hamiltonian, duration, **options))


@pytest.mark.parametrize("flipped, duration, anisotropy", [([10], 6.5, 1.0), ([10, 12], 7.0, 1.0), ([10], 7.0, 0.0)])
@pytest.mark.slow
def test_the_time_step_of_a_signal_from_outside_of_the_reference_window(monkeypatch, flipped, duration, anisotropy):
    """The reference window has 9 of the 16 spins and is at rest."""
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 9)
    problem = chain_at_rest(flipped, duration, anisotropy, time_step=0.1)
    exact = chain_at_rest(flipped, duration, anisotropy).compute(method="state_vector", target_error=1e-5).value
    assert exact < 0.8
    found = problem.compute(method="windowed_path_tube", target_error=0.015, largest_window=9)
    assert found.window_size == 16 and abs(found.value - exact) < found.estimated_error and found.converged
    large = large_windows(problem, 9)
    large.choose_time_steps(0.015)
    before = large.longer
    assert 0 < large.settle_time_steps(16, 0.015) < 0.015 and large.longer < before


def test_two_time_steps_that_agree_by_accident(monkeypatch):
    """At this time, steps that are 16 and 8 times as long give nearly the same value, but both are wrong."""
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 9)
    qubits, duration, time_step = pt.Qubits(pt.Chain(22)), 19.8, 0.025
    x, y = qubits.pauli_x, qubits.pauli_y
    hamiltonian = -0.5 * sum(x[i] * x[i + 1] + y[i] * y[i + 1] for i in range(21))
    state = qubits.computational_basis_state([int(i == 20) for i in range(22)])
    problem, *others = (pt.expectation(qubits.pauli_z[0], state, pt.time_evolution(hamiltonian, duration, time_step=factor * time_step))
                        for factor in (1, 8, 16))
    exact, half, value = (other.compute(method="state_vector").value for other in (problem, *others))
    large = large_windows(problem, 9)
    large.take_steps(16)
    assert 2 * abs(value - half) < 0.5 * abs(value - exact) < large.error_of_the_steps(22, 1024)


@pytest.mark.slow
def test_the_memory_limit_holds_when_the_time_steps_become_shorter(monkeypatch):
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 9)
    solver = Solver(chain_at_rest([10], 6.5, 1.0, time_step=0.05), "linked_clusters", 0.02, 1e9, 9, None, 4)
    solver.result()
    for memory_limit in (5e8, 2e8):
        large = LargeWindowSolver(solver.windows, memory_limit, 4, "path_tube")
        large.choose_time_steps(0.01)
        before = large.longer
        large.compute(0.01)
        used = [tubes.plan.bytes_of_matrices() for tubes in large.known.values() if tubes.readings]
        assert large.longer < before and 0.2 * memory_limit < max(used) <= memory_limit


@pytest.mark.parametrize("memory_limit", [2e8, 5e7])
def test_there_is_no_large_window_if_its_matrices_do_not_fit(monkeypatch, memory_limit):
    qubits, built, run_once = pt.Qubits(pt.Chain(60)), [], windowed_path_tube.path_tube.run_once
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = -0.5 * sum(x[i] * x[i + 1] + y[i] * y[i + 1] + 0.6 * z[i] * z[i + 1] for i in range(59))
    problem = pt.expectation(z[0], qubits.computational_basis_state([int(i == 28) for i in range(60)]), pt.time_evolution(hamiltonian, 15.0))

    def run(problem, plan, *options):
        built.append(plan.bytes_of_matrices())
        return run_once(problem, plan, *options)

    monkeypatch.setattr(windowed_path_tube.path_tube, "run_once", run)
    result = problem.compute(method="windowed_path_tube", target_error=0.003, largest_window=16, memory_limit=memory_limit)
    assert not result.converged and max(built, default=0) <= memory_limit


@pytest.mark.slow
def test_the_second_state_counts_at_all_times(monkeypatch):
    """The flipped spin starts just outside of the large window. At the end, the second state has changed little there by accident."""
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 13)
    monkeypatch.setattr(windowed_path_tube, "GROWTH", 1.1)
    qubits = pt.Qubits(pt.Chain(21))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = -0.5 * sum(x[i] * x[i + 1] + y[i] * y[i + 1] + 1.5 * z[i] * z[i + 1] for i in range(20))
    state = qubits.computational_basis_state([int(i == 18) for i in range(21)])
    problem = pt.expectation(0.5 * (z[1] + z[2]), state, pt.time_evolution(hamiltonian, 10.44, time_step=0.1))
    found = large_windows(problem).compute(0.05, most_sites=18)
    assert found.value == pytest.approx(1.0) and abs(problem.compute(method="state_vector").value - 1) > 0.15
    assert found.window_error > 0.05


@pytest.mark.slow
def test_longer_time_steps_do_not_miss_a_fast_drive(monkeypatch):
    """It has a period of two given steps, so that all longer ones see the same average."""
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 9)
    problem = chain_at_rest([], 7.0, drive=lambda still, x: lambda time: still + float(np.cos(20 * np.pi * time)) * x[10], time_step=0.05)
    given = problem.evolution
    assert all(evolution.splitting.follows_a_drive for evolution in (given, given.with_time_steps(4), given.adjoint(), given.then(given)))
    exact, coarse = (problem.with_evolution(given.with_time_steps(factor)).compute(method="state_vector", target_error=1.0).value
                     for factor in (1, 4))
    found = problem.compute(method="windowed_path_tube", target_error=0.01, largest_window=9)
    assert abs(coarse - exact) > 0.01 and abs(found.value - exact) < min(0.01, found.estimated_error)


def test_nothing_is_known_if_nothing_happens_in_the_reference_window(monkeypatch):
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 9)
    problem = chain_at_rest([10, 12, 14], 4.0, 0.5)
    large, (string,) = large_windows(problem, 9), problem.observable.terms
    large.choose_time_steps(0.02)
    windows = large.windows_of(large.families.supports[0], string, 16)
    assert windows.large.reading(16).discarded_weight > 0 and windows.reference.reading(16).discarded_weight == 0
    assert windows.value_and_error(16)[1] == np.inf
    assert problem.compute(method="windowed_path_tube", target_error=0.02, largest_window=9, max_configurations=16).estimated_error > 0


@pytest.mark.slow
def test_the_value_and_the_influence_of_the_edge_belong_to_the_same_windows(monkeypatch):
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 13)
    monkeypatch.setattr(windowed_path_tube, "SITES_FOR_EDGES", 9)
    large = large_windows(model("ordered", (8, 8), 1.6))
    support, influence = large.families.supports[0], []
    monkeypatch.setattr(large, "influence_of_the_edge", lambda *arguments: influence.append(turned(*arguments)) or influence[-1])
    turned = type(large).influence_of_the_edge.__get__(large)
    found = large.compute(0.02, 4096, most_sites=21)
    assert influence and max(size for size in large.series.sizes) > 9
    (string, _), = parts = large.parts(21)
    values = large.with_enough_configurations(parts, None, found.configurations)[0]
    assert found.value == pytest.approx(large.value_with(large.problems, found.window_size, 21, values), abs=1e-12)
    large.join(21)
    assert found.value != pytest.approx(large.value_with(large.problems, found.window_size, 21, values), abs=1e-9)


def test_there_is_no_time_series():
    with pytest.raises(ValueError, match="end of an evolution"):
        model("ordered", (3, 3), 0.5).time_series(method="windowed_path_tube")


@pytest.mark.slow
def test_given_time_steps_that_are_too_long_far_away(monkeypatch):
    """The couplings at the other end of the chain are strong. The exact windows do not know them, and there the given time steps are short enough."""
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 9)
    qubits = pt.Qubits(pt.Chain(16))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = -0.5 * sum((8 if i >= 10 else 1) * (x[i] * x[i + 1] + y[i] * y[i + 1] + 0.4 * z[i] * z[i + 1]) for i in range(15))
    state = qubits.computational_basis_state([int(i == 13) for i in range(16)])
    exact = pt.expectation(z[0], state, pt.time_evolution(hamiltonian, 6.0)).compute(method="state_vector", target_error=1e-3).value
    problem = pt.expectation(z[0], state, pt.time_evolution(hamiltonian, 6.0, time_step=0.1))
    found = problem.compute(method="windowed_path_tube", target_error=0.02, largest_window=9)
    assert 0.03 < abs(found.value - exact) < found.estimated_error and not found.converged


@pytest.mark.slow
def test_a_part_of_the_evolution_that_is_a_single_time_step(monkeypatch):
    """Longer time steps do not change this part. The couplings in it are strong, but only outside of the exact windows."""
    monkeypatch.setattr(windowed_path_tube, "LARGEST_REFERENCE", 9)
    qubits = pt.Qubits(pt.Chain(16))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z

    def evolution(shorter):
        def part(strength, duration, time_step):
            hamiltonian = -0.5 * sum((strength if i >= 9 else 1) * (x[i] * x[i + 1] + y[i] * y[i + 1]) for i in range(15))
            return pt.time_evolution(hamiltonian, duration, time_step=time_step / shorter)

        whole = period = part(6.21, 0.1, 0.1).then(part(1, 0.2, 0.05))
        for _ in range(35):
            whole = whole.then(period)
        return whole

    state = qubits.computational_basis_state([int(i == 15) for i in range(16)])
    exact, given = (pt.expectation(z[0], state, evolution(shorter)).compute(method="state_vector").value for shorter in (16, 1))
    large = large_windows(pt.expectation(z[0], state, evolution(1)), 9)
    large.choose_time_steps(0.02)
    assert 0.01 < abs(exact - given) < large.settle_time_steps(16, 0.02)
