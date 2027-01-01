"""The compiled state-vector kernel against the NumPy kernel and an independent reference."""
import numpy as np
import pytest
from exact import exact_expectation

import pathtube as pt
from pathtube import state_vector
from pathtube.evolution import split_by_support


def random_unitary(generator, conserving):
    if not conserving:
        return np.linalg.qr(generator.normal(size=(4, 4)) + 1j * generator.normal(size=(4, 4)))[0]
    block = np.linalg.qr(generator.normal(size=(2, 2)) + 1j * generator.normal(size=(2, 2)))[0]
    matrix = np.diag(np.exp(1j * generator.uniform(0, 6, 4)))
    matrix[1:3, 1:3] = block
    return matrix


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("conserving", [False, True])
def test_random_gates_on_all_pairs(conserving, compiled):
    """15 qubits, so that gates act inside the blocks of the kernel, between two blocks, and on whole blocks."""
    qubits, generator = pt.Qubits(15), np.random.default_rng(1)
    pairs = [(0, 1), (13, 14), (14, 13), (2, 14), (13, 3), (12, 13)] + [tuple(generator.permutation(15)[:2]) for _ in range(20)]
    evolution = pt.Circuit([pt.gates.unitary(random_unitary(generator, conserving), int(i), int(j)) for i, j in pairs])
    state = qubits.computational_basis_state(generator.integers(0, 2, 15))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    observable = (z[14] + 0.4 * (x[2] * x[14] + y[2] * y[14]) + 0.7 * y[13] * x[14] + 0.2 * z[0] * z[5] * z[13] + 0.3 * x[1]
                  - x[0] * y[14] * y[3] * z[7])
    problem = state_vector.StateVector(pt.expectation(observable, state, evolution), compiled=compiled)
    assert (problem.ones >= 0) == conserving
    strings = list(observable.terms)
    value = problem.expectation_values(strings, [evolution.duration])[0] @ [observable.terms[string].real for string in strings]
    assert value == pytest.approx(exact_expectation(observable, state, evolution), abs=1e-11)


@pytest.mark.parametrize("compiled", [False, True])
def test_derivatives(compiled):
    qubits = pt.Qubits(7)
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = 0.25 * sum(p[i] * p[i + 1] for p in (x, y, z) for i in range(6))
    for observable, perturbation in ((z[3], sum(z[i] * z[i + 1] for i in range(6))), (x[3] * x[2], x[1] * x[2]), (z[2] + x[3], z[1] * z[2])):
        def problem(strength):
            return pt.expectation(observable, qubits.neel_state(), pt.time_evolution(hamiltonian + strength * perturbation, 0.8, time_step=0.1))

        difference = np.subtract(*(exact_expectation(observable, qubits.neel_state(), problem(s).evolution) for s in (1e-4, -1e-4))) / 2e-4
        keep_all = not (state_vector.conserves_ones(observable) or state_vector.conserves_ones(perturbation))
        matrices = {pair: part.matrix(pair) for pair, part in split_by_support(perturbation).items()}
        solver = state_vector.StateVector(problem(0), keep_all, compiled)
        assert solver.derivative(observable, matrices) == pytest.approx(difference, abs=1e-6)


@pytest.mark.parametrize("field", [0.0, 0.7])
def test_the_number_of_threads_changes_nothing(field, monkeypatch):
    qubits = pt.Qubits(pt.SquareLattice(3, 6))
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = 0.25 * sum(p[i] * p[j] for p in (x, y, z) for i, j in qubits.lattice.bonds) + field * sum(x)
    expectation = pt.expectation(z[7] + x[3] * x[4], qubits.neel_state(), pt.time_evolution(hamiltonian, 0.4, time_step=0.1))
    results = []
    for threads in ("1", "5"):
        monkeypatch.setenv("PATHTUBE_THREADS", threads)
        result = expectation.compute(method="state_vector")
        results.append((result.value, result.derivative(x[3] * x[4]).value))
    assert results[0] == results[1]


def test_input_of_the_kernel_is_checked():
    basis = state_vector.Basis(4, 2)
    assert basis.size == 6 and basis.index(0b0111) == -1 and basis.index(0b10011) == -1
    for call in (lambda: state_vector.Basis(4, 5), lambda: basis.apply(np.zeros(5, dtype=complex), [(0, 1)], np.eye(4)[None], 1),
                 lambda: basis.apply(np.zeros(6, dtype=complex), [(0, 4)], np.eye(4)[None], 1),
                 lambda: basis.apply(np.zeros(6, dtype=complex), [(0, 1), (1, 2)], np.eye(4)[None], 1)):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("qubits, ones", [(30, 2), (24, 3), (62, 1), (45, 2), (16, 13), (20, 20), (18, 0)])
def test_a_few_ones_on_many_qubits(qubits, ones):
    """Only the blocks that hold something are stored, and both kernels number the configurations in the same way."""
    generator, compiled, plain = np.random.default_rng(3), state_vector.Basis(qubits, ones), state_vector.NumpyBasis(qubits, ones)
    assert compiled.size == plain.size == state_vector.comb(qubits, ones)
    assert np.all(np.diff(plain.configurations) > 0) and [compiled.index(int(c)) for c in plain.configurations[::7]] == list(range(0, plain.size, 7))
    assert compiled.index((1 << (ones + 1)) - 1 if ones < qubits else 0) == -1
    state = generator.normal(size=plain.size) + 1j * generator.normal(size=plain.size)
    state /= np.linalg.norm(state)
    pairs = [tuple(int(q) for q in generator.permutation(qubits)[:2]) for _ in range(30)]
    matrices = np.array([random_unitary(generator, True) for _ in pairs])
    results = [state.copy(), state.copy()]
    compiled.apply(results[0], pairs, matrices, 2)
    plain.apply(results[1], pairs, matrices)
    assert np.allclose(*results, atol=1e-12)
    flips, signs = zip(*((1 << i | 1 << j, 1 << i | 1 << j) if k % 2 else (0, 1 << i | 1 << j) for k, (i, j) in enumerate(pairs)))
    assert np.allclose(compiled.expectation_values(state, flips, signs, 2), plain.expectation_values(state, flips, signs), atol=1e-12)
    back = [basis.carry_back(state.copy(), results[0].copy(), pairs, range(30), matrices, 2) for basis in (compiled, plain)]
    assert np.allclose(*back, atol=1e-12)


def test_a_flipped_qubit_in_a_large_lattice():
    qubits = pt.Qubits(pt.SquareLattice(7, 7))
    exchange = 0.25 * sum(qubits.pauli_x[i] * qubits.pauli_x[j] + qubits.pauli_y[i] * qubits.pauli_y[j] for i, j in qubits.lattice.bonds)
    hopping = np.zeros((49, 49))
    for i, j in qubits.lattice.bonds:
        hopping[i, j] = hopping[j, i] = 0.5
    energies, vectors = np.linalg.eigh(hopping)
    stays = abs((vectors[24] ** 2) @ np.exp(-1j * 2.0 * energies)) ** 2
    state = qubits.computational_basis_state([int(site == 24) for site in range(49)])
    result = pt.expectation(qubits.pauli_z[24], state, pt.time_evolution(exchange, 2.0)).compute(target_error=1e-3)
    assert result.number_of_amplitudes == 49 and abs(result.value - (1 - 2 * stays)) < 1e-3


def test_the_memory_limit_holds_for_derivatives():
    qubits = pt.Qubits(18)
    x, y = qubits.pauli_x, qubits.pauli_y
    evolution = pt.time_evolution(0.25 * sum(x[i] * x[i + 1] + y[i] * y[i + 1] for i in range(17)), 2.0, time_step=0.1)
    state = qubits.computational_basis_state([int(site == 9) for site in range(18)])
    result = pt.expectation(x[8] * x[9], state, evolution).compute(memory_limit="2MB", target_error=0.1)
    assert result.derivative(x[8] * x[9] + y[8] * y[9]).estimated_error < 1e-12
    with pytest.raises(ValueError, match="memory_limit"):
        result.derivative(x[8] * x[9])
