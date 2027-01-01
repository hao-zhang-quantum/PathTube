"""Windows in the mean field of their surroundings."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import pathtube as pt
from pathtube import linked_cluster
from pathtube.embedded_windows import EmbeddedWindows, Surroundings, can_be_embedded
from pathtube.evolution import Evolution
from pathtube.operators import Operator
from pathtube.state_vector import StateVector
from pathtube.window_problems import WindowProblems


def windows_of(expectation, most_sites=9, times=None):
    times = [expectation.evolution.duration] if times is None else times
    return WindowProblems(expectation, np.array(times), linked_cluster.window_families(expectation, most_sites), 1e9)


def ising(shape, duration, field=1.0, tilt=0.0, time_step=0.05):
    qubits = pt.Qubits(pt.SquareLattice(*shape))
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = -sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - field * sum(x) + tilt * sum(z)
    return pt.expectation(z[shape[0] // 2, shape[1] // 2], qubits.all_zeros(), pt.time_evolution(hamiltonian, duration, time_step=time_step))


def random_chain(sites, duration, seed):
    """With all kinds of couplings, and another state on every qubit."""
    random, qubits = np.random.default_rng(seed), pt.Qubits(sites)
    letters = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    couplings = sum(random.normal() * a[i] * b[i + 1] for i in range(sites - 1) for a in letters for b in letters)
    fields = sum(random.normal() * a[i] for i in range(sites) for a in letters)
    state = qubits.product_state(random.normal(size=(sites, 2)) + 1j * random.normal(size=(sites, 2)))
    return pt.expectation(qubits.pauli_z[sites // 2], state, pt.time_evolution(couplings + fields, duration, time_step=0.05))


def test_a_window_that_holds_everything_stays_as_it_is():
    problem = random_chain(7, 0.6, 1)
    windows = windows_of(problem, 7)
    region = (1 << 7) - 1
    number = EmbeddedWindows(windows).pose(region)[0]
    assert not EmbeddedWindows(windows).labels_of_the_edge(number)
    exact = problem.compute(method="state_vector").value
    for problems in (windows, EmbeddedWindows(windows)):
        assert problems.value(problems.families.sizes[-1])[-1] == pytest.approx(exact, abs=1e-12)


def test_the_first_round_against_an_evolution_with_the_field_written_out():
    """The field of qubits that keep their initial state is that of a Hamiltonian on the window alone."""
    problem = random_chain(9, 0.5, 2)
    embedded = EmbeddedWindows(windows_of(problem, 5), rounds=0)
    region = sum(1 << site for site in range(2, 7))
    number, _ = embedded.pose(region)
    found = embedded.expectation_values([(number, [((number[4], "Z"),)])], embedded.times)[0][-1, 0]
    # The same, with the qubits outside replaced by their polarizations in every term of the Hamiltonian
    random, inside = np.random.default_rng(2), pt.Qubits(5)
    strengths = random.normal(size=(8, 3, 3))
    fields = random.normal(size=(9, 3))
    states = random.normal(size=(9, 2)) + 1j * random.normal(size=(9, 2))
    states = states / np.linalg.norm(states, axis=1)[:, None]
    paulis = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    polarizations = np.einsum("si,aij,sj->sa", states.conj(), paulis, states).real
    letters, hamiltonian = (inside.pauli_x, inside.pauli_y, inside.pauli_z), 0
    for a in range(3):
        for site in range(5):
            hamiltonian = hamiltonian + fields[site + 2, a] * letters[a][site]
        for b in range(3):
            hamiltonian = hamiltonian + sum(strengths[site + 2, a, b] * letters[a][site] * letters[b][site + 1] for site in range(4))
        hamiltonian = hamiltonian + strengths[1, :, a] @ polarizations[1] * letters[a][0] + strengths[6, a] @ polarizations[7] * letters[a][4]
    written_out = pt.expectation(inside.pauli_z[2], inside.product_state(states[2:7]), pt.time_evolution(hamiltonian, 0.5, time_step=0.002))
    assert found == pytest.approx(written_out.compute(method="state_vector").value, abs=5e-3)
    without_field = embedded.without_field.expectation_values([(number, [((number[4], "Z"),)])], embedded.times)[0][-1, 0]
    assert abs(without_field - found) > 5e-2


@pytest.mark.parametrize("duration, field, tilt", [(0.8, 1.0, 0.0), (0.6, 1.5, 0.4), (0.6, 2.0, 0.2)])
def test_small_windows_are_more_accurate_with_the_field(duration, field, tilt):
    problem = ising((4, 5), duration, field, tilt)
    exact, windows = problem.compute(method="state_vector").value, windows_of(problem, 9)
    embedded = EmbeddedWindows(windows)
    for size in (5, 9):
        without, within = (abs(problems.value(size)[-1] - exact) for problems in (windows, embedded))
        assert within < 0.1 * without


def test_equal_surroundings_are_found_once():
    windows = windows_of(ising((14, 14), 0.3), 5)
    embedded = EmbeddedWindows(windows, rounds=1)
    for problems in (windows, embedded):
        problems.value(5)
    assert len(embedded.solved) == len(windows.solved) and len(embedded.surroundings.densities) == 1


def test_conserved_quantities_are_kept():
    qubits = pt.Qubits(pt.SquareLattice(4, 4))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = sum(x[i] * x[j] + y[i] * y[j] + z[i] * z[j] for i, j in qubits.lattice.bonds)
    problem = pt.expectation(z[1, 1], qubits.neel_state(), pt.time_evolution(hamiltonian, 0.3, time_step=0.05))
    embedded = EmbeddedWindows(windows_of(problem, 5))
    embedded.value(5)
    assert embedded.conserving and embedded.table.conserving.all()


def test_the_problem_of_a_window_has_the_same_gates():
    """The path tube takes the problem, and the kernel for small windows takes the table."""
    embedded = EmbeddedWindows(windows_of(random_chain(9, 0.4, 3), 5))
    number, _ = embedded.pose(sum(1 << site for site in range(3, 8)))
    string = ((number[4], "Z"),)
    from_the_table = embedded.expectation_values([(number, [string])], embedded.times)[0][-1, 0]
    assert embedded.problem(number, Operator({string: 1.0})).compute(method="state_vector").value == pytest.approx(from_the_table, abs=1e-12)


@pytest.mark.parametrize("letter", ["X", "Z"])
def test_a_uniform_derivative_is_the_sum_of_its_parts(letter):
    """Products of gates are kept for the objects that they were made of, so a field must not be made of new ones for every window."""
    problem = ising((6, 6), 0.5, 1.5)
    parts = [Operator({((site, letter),): 1.0}) for site in range(36)]
    together, one_by_one = (EmbeddedWindows(windows_of(problem, 8)) for _ in range(2))
    sizes = [size for size in together.families.sizes if size <= 8]
    found = together.derivative(sizes[-1], sum(parts[1:], parts[0]), 1e9)[-1]
    values = [one_by_one.derivative(sizes[-1], part, 1e9)[-1] for part in parts]
    assert found == pytest.approx(np.nansum(values), abs=1e-11) and np.isfinite(found)


@pytest.mark.parametrize("letter", ["X", "Y", "Z"])
def test_a_derivative_leaves_the_field_as_it_is(letter):
    """Against differences: the strength of a term is changed in the gates of the Hamiltonian, and not in those of the field."""
    embedded = EmbeddedWindows(windows_of(random_chain(9, 0.4, 6), 5))
    number, _ = embedded.pose(sum(1 << site for site in range(2, 7)))
    problem = embedded.problem(number, Operator({((number[4], "Z"),): 1.0}))
    matrix = Operator({((0, letter),): 1.0}).matrix((0,))
    fields = [gate for gate in problem.evolution.gates if gate.generator.is_a_field]
    assert {gate.qubits for gate in fields} == {(number[2],), (number[6],)}

    def value(strength):
        gates = []
        for gate in problem.evolution.gates:
            if len(gate.qubits) == 1 and not gate.generator.is_a_field:
                energies, states = np.linalg.eigh(gate.generator.hamiltonian + strength * matrix)
                gate = gate.changed(matrix=states * np.exp(-1j * gate.generator.duration * energies) @ states.conj().T)
            gates.append(gate)
        changed = StateVector(problem.with_evolution(Evolution(gates, problem.evolution.duration)))
        return changed.expectation_values(list(problem.observable.terms), [problem.evolution.duration])[0][0]

    found = StateVector(problem).derivative(problem.observable, {(site,): matrix for site in range(5)})
    assert found == pytest.approx((value(1e-4) - value(-1e-4)) / 2e-4, abs=1e-6)


def test_threads_that_need_fields_at_the_same_time_do_not_disturb_each_other():
    problem = random_chain(24, 0.4, 5)
    windows = windows_of(problem, 5)
    alone, together = EmbeddedWindows(windows, rounds=1), EmbeddedWindows(windows, rounds=1)
    regions = [sum(1 << site for site in range(first, first + 5)) for first in range(20)]
    for problems in (alone, together):
        problems.prepare(regions)
    numbers = [[problems.pose(region)[0] for region in regions] for problems in (alone, together)]
    with ThreadPoolExecutor(20) as pool:
        found = list(pool.map(lambda number: together.problem(number, Operator({((0, "Z"),): 1.0})), numbers[1]))
    for number, other in zip(numbers[0], found):
        expected = alone.problem(number, Operator({((0, "Z"),): 1.0})).evolution.gates
        assert len(expected) == len(other.evolution.gates)
        assert all(np.array_equal(a.matrix, b.matrix) and a.qubits == b.qubits for a, b in zip(expected, other.evolution.gates))


def test_density_matrices_belong_to_a_state():
    windows = windows_of(random_chain(8, 0.5, 4), 5)
    surroundings = Surroundings(windows, 2)
    surroundings.prepare(range(8))
    for density in surroundings.densities:
        assert len(density) == len(surroundings.times) + 1
        assert np.trace(density, axis1=1, axis2=2) == pytest.approx(1)
        assert np.linalg.eigvalsh(density).min() > -1e-12


def test_long_range_couplings_are_left_as_they_are():
    qubits = pt.Qubits(16)
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = sum(z[i] * z[j] / abs(i - j) for i in range(16) for j in range(i)) + sum(x)
    problem = pt.expectation(z[8], qubits.all_zeros(), pt.time_evolution(hamiltonian, 0.2, time_step=0.05))
    assert not can_be_embedded(windows_of(problem, 5)) and can_be_embedded(windows_of(ising((4, 4), 0.2), 5))


def test_two_kinds_of_fields_for_the_same_windows_do_not_mix():
    """The gates of the windows have the same names in both, although they are different."""
    perturbation = Operator({((4, "X"),): 1.0})

    def derivative(first):
        windows = windows_of(random_chain(9, 0.8, 2), 5)
        for problems in (windows, EmbeddedWindows(windows, rounds=0))[:first]:
            problems.derivative(5, perturbation, 1e9)
        return EmbeddedWindows(windows, rounds=1).derivative(5, perturbation, 1e9)

    assert derivative(1) == pytest.approx(derivative(0), abs=1e-12) and derivative(2) == pytest.approx(derivative(0), abs=1e-12)


@pytest.mark.parametrize("shape", [(6, 6), (5, 8)])
def test_fields_that_vanish_leave_the_windows_as_they_are(shape):
    """In a state along x, the average of Z is zero everywhere, although the other averages are not the same near the boundary."""
    qubits = pt.Qubits(pt.SquareLattice(*shape))
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = -sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - 3.0 * sum(x)
    expectation = pt.expectation(x[2, 3], qubits.product_state([[1, 1]] * len(qubits)), pt.time_evolution(hamiltonian, 0.8, time_step=0.1))
    windows = windows_of(expectation, 12)
    embedded = EmbeddedWindows(windows)
    for size in windows.families.sizes:
        assert embedded.updates_needed(size) == windows.updates_needed(size) and embedded.value(size) == pytest.approx(windows.value(size), abs=1e-13)
    assert not embedded.fields


def test_the_same_field_from_different_surroundings():
    """Along x, the qubits outside point in different directions, but only their average of Z acts on the window."""
    qubits = pt.Qubits(pt.SquareLattice(6, 6))
    x, z = qubits.pauli_x, qubits.pauli_z
    evolution = pt.time_evolution(sum(z[i] * z[j] for i, j in qubits.lattice.bonds) + 0.4 * sum(z), 0.8, time_step=0.1)
    angles = np.random.default_rng(3).uniform(0, 2 * np.pi, 36)
    state = qubits.product_state([[1, 0.5 * np.exp(1j * angle)] for angle in angles])
    embedded = EmbeddedWindows(windows_of(pt.expectation(x[2, 3], state, evolution), 9))
    embedded.value(9)
    assert len(set(embedded.surroundings.class_of.values())) > 5 and len(embedded.fields) == 1
