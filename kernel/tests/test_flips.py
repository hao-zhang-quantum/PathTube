"""Conserved particle numbers that are hidden because 0 and 1 are exchanged on some qubits."""
import time

import numpy as np
import pytest

import pathtube as pt
from pathtube.flips import flips_that_conserve_ones


def in_other_names(qubits, operator_of, flipped):
    """operator_of(x, y, z), with 0 and 1 exchanged on the flipped qubits. The test does not use the functions of the package for this."""
    signs = [-1.0 if qubit in flipped else 1.0 for qubit in range(qubits.number_of_qubits)]
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    return operator_of(list(x), [sign * y[k] for k, sign in enumerate(signs)], [sign * z[k] for k, sign in enumerate(signs)])


def hopping_with_interactions(seed, sites, flipped):
    """A random model that conserves the number of particles, on a ring with a few longer bonds, and an observable."""
    random = np.random.default_rng(seed)
    bonds = [(i, (i + 1) % sites) for i in range(sites)] + [tuple(random.choice(sites, 2, replace=False).tolist()) for _ in range(3)]
    strengths, fields, ones = random.normal(size=(len(bonds), 2)), random.normal(size=sites), random.integers(0, 2, sites).tolist()
    weights = random.normal(size=sites)
    qubits = pt.Qubits(sites)

    def hamiltonian(x, y, z):
        pairs = sum(a * (x[i] * x[j] + y[i] * y[j]) + b * z[i] * z[j] for (i, j), (a, b) in zip(bonds, strengths))
        return pairs + sum(field * z[k] for k, field in enumerate(fields))

    def observable(x, y, z):
        return 0.3 + sum(weight * z[k] for k, weight in enumerate(weights)) + x[0] * x[1] + y[0] * y[1] + x[2] * y[3] - y[2] * x[3]

    state = qubits.computational_basis_state([one ^ (qubit in flipped) for qubit, one in enumerate(ones)])
    return pt.expectation(in_other_names(qubits, observable, flipped), state,
                          pt.time_evolution(in_other_names(qubits, hamiltonian, flipped), 0.8, time_step=0.1))


@pytest.mark.parametrize("seed", range(6))
def test_the_names_of_the_states_do_not_matter(seed):
    sites = 9
    flipped = frozenset(np.random.default_rng(seed + 100).choice(sites, 4, replace=False).tolist())
    plain, renamed = (hopping_with_interactions(seed, sites, names).compute(method="state_vector") for names in (frozenset(), flipped))
    assert renamed.value == pytest.approx(plain.value, abs=1e-10)
    assert renamed.number_of_amplitudes == plain.number_of_amplitudes < 2 ** sites / 3


@pytest.mark.parametrize("method", ["state_vector", "linked_clusters", "path_tube"])
def test_derivatives_and_time_series_in_other_names(method):
    sites, flipped = 8, frozenset({1, 2, 6})
    options = {"max_configurations": 4096} if method == "path_tube" else {"largest_window": 8} if method == "linked_clusters" else {}
    qubits, found = pt.Qubits(sites), []
    for names in (frozenset(), flipped):
        problem = hopping_with_interactions(3, sites, names)
        result = problem.compute(method=method, target_error=None if options.get("max_configurations") else 0.5, **options)
        changes = [in_other_names(qubits, change, names) for change in (lambda x, y, z: z[2], lambda x, y, z: x[1] * x[2] + y[1] * y[2],
                                                                       lambda x, y, z: x[1] * y[2], lambda x, y, z: y[1] * z[2])]
        found.append([result.value] + [result.derivative(with_respect_to=change).value for change in changes])
        if method == "state_vector":
            found[-1] += problem.time_series(method=method).values.tolist()
    assert found[1] == pytest.approx(found[0], abs=1e-8)
    assert abs(found[0][1]) > 1e-3 and abs(found[0][2]) > 1e-3


def test_one_particle_written_as_zero_among_many_sites():
    """The number of amplitudes is that of one particle, also if its first site is written the other way round."""
    sites, start = 41, 25
    qubits = pt.Qubits(sites)

    def hamiltonian(x, y, z):
        return -0.5 * sum(x[k] * x[k + 1] + y[k] * y[k + 1] for k in range(sites - 1)) - 0.0125 * sum((k - 20) ** 2 * z[k] for k in range(sites))

    values = []
    for flipped in (frozenset(), frozenset({start})):
        state = qubits.computational_basis_state([int((k == start) != (k in flipped)) for k in range(sites)])
        position = in_other_names(qubits, lambda x, y, z: sum(-0.5 * k * z[k] for k in range(sites)), flipped)
        begin = time.perf_counter()
        result = pt.expectation(position, state, pt.time_evolution(in_other_names(qubits, hamiltonian, flipped), 2.0)).compute(target_error=0.01)
        values.append((result.value, result.number_of_amplitudes))
        assert time.perf_counter() - begin < 30
    assert values[0][1] == values[1][1] == sites and values[1][0] == pytest.approx(values[0][0], abs=1e-9)


def test_which_qubits_are_flipped():
    qubits = pt.Qubits(5)
    x, y = qubits.pauli_x, qubits.pauli_y

    def flips(signs, state=(1, 0, 0, 0, 0), extra=0):
        hamiltonian = sum(x[i] * x[j] + sign * y[i] * y[j] for (i, j), sign in signs.items()) + extra
        return flips_that_conserve_ones(qubits.computational_basis_state(list(state)), pt.time_evolution(hamiltonian, 1.0, time_step=0.5).gates)

    assert flips({(0, 1): 1, (1, 2): 1}) == frozenset()                                 # conserved as it is
    assert flips({(0, 1): -1, (1, 2): 1, (3, 4): 1}) in ({0}, {1, 2})                   # one or two ones: the smaller number
    assert flips({(0, 1): -1, (1, 2): 1, (3, 4): 1}) == {0}
    assert flips({(0, 1): -1, (1, 2): -1, (0, 2): -1}) == frozenset()                   # contradictory
    assert flips({(0, 1): 0.5}) == frozenset()                                          # not conserved in any names
    assert flips({(0, 1): -1}, extra=x[3]) == frozenset()
    plus = qubits.product_state([[1, 1]] + [[1, 0]] * 4)
    assert flips_that_conserve_ones(plus, pt.time_evolution(x[0] * x[1] - y[0] * y[1], 1.0, time_step=0.5).gates) == frozenset()


def test_the_path_tube_is_shown_in_the_given_names():
    qubits = pt.Qubits(4)
    x, y = qubits.pauli_x, qubits.pauli_y
    problem = pt.expectation(qubits.pauli_z[1], qubits.all_zeros(), pt.time_evolution(x[0] * x[1] - y[0] * y[1] + x[1] * x[2] - y[1] * y[2], 0.5,
                                                                                    time_step=0.1))
    assert flips_that_conserve_ones(problem.initial_state, problem.evolution.gates)
    result = problem.compute(method="path_tube", max_configurations=64)
    assert result._expectation.flipped_qubits == frozenset()
    assert np.allclose(result._expectation.initial_state.single_qubit_states, problem.initial_state.single_qubit_states)
    assert result.value == pytest.approx(problem.compute(method="state_vector").value, abs=1e-9)
